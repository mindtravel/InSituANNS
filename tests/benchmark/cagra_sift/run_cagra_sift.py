#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import time
import threading
import resource
from pathlib import Path

import numpy as np


def read_bvecs(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    item_size = 4 + dim
    total = path.stat().st_size // item_size
    if n is None:
        n = total - offset
    n = min(n, total - offset)
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=offset * item_size, shape=(n, item_size))
    return np.ascontiguousarray(raw[:, 4:], dtype=np.float32)


def read_u8bin(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    with path.open("rb") as f:
        n_total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if n is None:
        n = n_total - offset
    n = min(n, n_total - offset)
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + offset * dim, shape=(n, dim))
    return np.ascontiguousarray(raw, dtype=np.float32)


def read_ibin(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.int32, mode="r", offset=8, shape=(total, dim))
    return np.asarray(raw, dtype=np.int64)


def read_fbin(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(total, dim))
    return np.asarray(raw, dtype=np.float32)


def read_vectors_auto(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    if path.suffix == '.bin':
        return read_u8bin(path, n=n, offset=offset)
    return read_bvecs(path, n=n, offset=offset)


def read_gt_indices_auto(path: Path, max_rows: int | None = None) -> np.ndarray:
    if path.suffix == '.bin':
        return read_ibin(path, max_rows=max_rows)
    return read_ivecs(path, max_rows=max_rows)


def read_gt_dist_auto(path: Path, max_rows: int | None = None) -> np.ndarray:
    if path.suffix == '.bin':
        return read_fbin(path, max_rows=max_rows)
    return read_fvecs(path, max_rows=max_rows)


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


def threshold_recall_at_k(distances: np.ndarray, gt_distances: np.ndarray, k: int) -> float:
    kk = min(k, distances.shape[1], gt_distances.shape[1])
    if kk <= 0:
        return 0.0
    thresholds = np.sqrt(np.maximum(gt_distances[: distances.shape[0], kk - 1], 0.0)) + 1e-3
    result_distances = np.sqrt(np.maximum(distances[:, :kk], 0.0))
    hits = result_distances <= thresholds[:, None]
    return float(np.count_nonzero(hits)) / float(distances.shape[0] * kk)


def overlap_recall_at_k(indices: np.ndarray, gt_indices: np.ndarray, k: int) -> float:
    kk = min(k, indices.shape[1], gt_indices.shape[1])
    if kk <= 0:
        return 0.0
    total_hits = 0
    for q in range(indices.shape[0]):
        gt_row = set(int(x) for x in gt_indices[q, :kk] if int(x) >= 0)
        hits = 0
        for idx in indices[q, :kk]:
            if int(idx) >= 0 and int(idx) in gt_row:
                hits += 1
        total_hits += hits
    return float(total_hits) / float(indices.shape[0] * kk)



class PeakMemorySampler:
    def __init__(self, interval_seconds: float = 0.05, sample_gpu: bool = False):
        self.interval_seconds = interval_seconds
        self.sample_gpu = sample_gpu
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss_kb = 0
        self.peak_gpu_used_bytes = 0

    @staticmethod
    def current_rss_kb() -> int:
        with open('/proc/self/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    parts = line.split()
                    return int(parts[1]) if len(parts) >= 2 else 0
        return 0

    @staticmethod
    def current_gpu_used_bytes() -> int:
        try:
            from numba import cuda
            ctx = cuda.current_context()
            free_bytes, total_bytes = ctx.get_memory_info()
            return int(total_bytes - free_bytes)
        except Exception:
            return 0

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            self.peak_rss_kb = max(self.peak_rss_kb, self.current_rss_kb())
            if self.sample_gpu:
                self.peak_gpu_used_bytes = max(self.peak_gpu_used_bytes, self.current_gpu_used_bytes())
            self._stop.wait(self.interval_seconds)

    def __enter__(self):
        self.peak_rss_kb = self.current_rss_kb()
        if self.sample_gpu:
            self.peak_gpu_used_bytes = self.current_gpu_used_bytes()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak_rss_kb = max(self.peak_rss_kb, self.current_rss_kb())
        if self.sample_gpu:
            self.peak_gpu_used_bytes = max(self.peak_gpu_used_bytes, self.current_gpu_used_bytes())


def current_maxrss_kb() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes. macOS reports bytes; this repo runs on Linux, keep a guard.
    return int(value if value < 10**10 else value // 1024)


def args_to_json(args: argparse.Namespace) -> str:
    data = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            data[key] = str(value)
        elif isinstance(value, list):
            data[key] = [str(x) if isinstance(x, Path) else x for x in value]
        else:
            data[key] = value
    return json.dumps(data, sort_keys=True, ensure_ascii=False)

def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def default_sift_root() -> Path:
    return Path(os.environ.get("INSITUANN_SIFT_ROOT", "/workspace/sift1b"))


def scale_to_env_suffix(scale: str) -> str:
    scale = scale.upper()
    if scale == "1000M":
        return "1B"
    return scale


def default_base_path(scale: str) -> Path:
    suffix = scale_to_env_suffix(scale)
    root = default_sift_root()
    default_map = {
        "1M": root / "base_100m.bin",
        "10M": root / "base_10m.bin",
        "100M": root / "base_100m.bin",
        "1B": root / "base_1b.bin",
    }
    return Path(os.environ.get(f"INSITUANN_SIFT_BASE_{suffix}", str(default_map[suffix])))


def default_query_path() -> Path:
    return Path(os.environ.get("INSITUANN_SIFT_QUERY", str(default_sift_root() / "query.bin")))


def default_gt_idx_path(scale: str) -> Path:
    suffix = scale_to_env_suffix(scale)
    root = default_sift_root()
    default_map = {
        "1M": root / "groundtruth_1m.bin",
        "10M": root / "groundtruth_10m.bin",
        "100M": root / "groundtruth_100m.bin",
        "1B": root / "groundtruth_1b.bin",
    }
    return Path(os.environ.get(f"INSITUANN_SIFT_GT_{suffix}", str(default_map[suffix])))


def default_gt_dist_path(scale: str) -> Path | None:
    suffix = scale_to_env_suffix(scale)
    value = os.environ.get(f"INSITUANN_SIFT_GT_DIST_{suffix}")
    return Path(value) if value else None


def to_device_array(arr: np.ndarray):
    from numba import cuda
    return cuda.to_device(np.ascontiguousarray(arr, dtype=np.float32))


def search_cagra(index, queries: np.ndarray, topk: int, batch_size: int, itopk_size: int, search_width: int, algo: str):
    from cuvs.neighbors import cagra

    all_dist = []
    all_idx = []
    t0 = time.perf_counter()
    for start in range(0, len(queries), batch_size):
        q = queries[start:start + batch_size]
        d_q = to_device_array(q)
        params = cagra.SearchParams(
            max_queries=batch_size,
            itopk_size=itopk_size,
            search_width=search_width,
            algo=algo,
        )
        d_dist, d_idx = cagra.search(params, index, d_q, topk)
        all_dist.append(np.asarray(d_dist))
        all_idx.append(np.asarray(d_idx))
    search_seconds = time.perf_counter() - t0
    return np.vstack(all_dist), np.vstack(all_idx), search_seconds


def main() -> None:
    from cuvs.neighbors import cagra

    parser = argparse.ArgumentParser(description="cuVS CAGRA benchmark on SIFT subsets")
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--out-dir", type=Path, default=repo_root / "bishe/01_experiments/raw_results/cagra_sift")
    parser.add_argument("--scale", type=str, default="1M")
    parser.add_argument("--base-path", type=Path, default=None)
    parser.add_argument("--query-path", type=Path, default=None)
    parser.add_argument("--gt-idx-path", type=Path, default=None)
    parser.add_argument("--gt-dist-path", type=Path, default=None)
    parser.add_argument("--n-vectors", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=10_000)
    parser.add_argument("--batch-sizes", type=int, nargs='+', default=[8, 256, 1024])
    parser.add_argument("--itopk-sizes", type=int, nargs='+', default=[32, 64, 128, 256])
    parser.add_argument("--search-widths", type=int, nargs='+', default=[1])
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--graph-degree", type=int, default=64)
    parser.add_argument("--intermediate-graph-degree", type=int, default=128)
    parser.add_argument("--build-algo", type=str, default="ivf_pq", choices=["ivf_pq", "nn_descent"])
    parser.add_argument("--search-algo", type=str, default="auto", choices=["auto", "single_cta", "multi_cta"])
    args = parser.parse_args()

    scale = args.scale.upper()
    scale_n = {"1M": 1_000_000, "10M": 10_000_000, "100M": 100_000_000, "1B": 1_000_000_000, "1000M": 1_000_000_000}
    if scale not in scale_n:
        raise ValueError(f"unsupported scale: {args.scale}")

    base_path = args.base_path or default_base_path(scale)
    query_path = args.query_path or default_query_path()
    gt_idx_path = args.gt_idx_path or default_gt_idx_path(scale)
    gt_dist_path = args.gt_dist_path or default_gt_dist_path(scale)
    n_vectors = args.n_vectors or scale_n[scale]
    run_config_json = args_to_json(args)

    xb = read_vectors_auto(base_path, n_vectors)
    xq = read_vectors_auto(query_path, args.max_queries)
    gt = read_gt_indices_auto(gt_idx_path, len(xq))
    gt_dist = read_gt_dist_auto(gt_dist_path, len(xq)) if gt_dist_path else gt.astype(np.float32)
    if len(gt) < len(xq):
        xq = xq[: len(gt)]
        gt_dist = gt_dist[: len(gt)]

    dim = xb.shape[1]
    print(f"[cagra] scale={scale} base={base_path} query={query_path} gt={gt_idx_path}")
    print(f"[cagra] n_vectors={len(xb)} n_queries={len(xq)} dim={dim} graph_degree={args.graph_degree} build_algo={args.build_algo}")

    d_xb = to_device_array(xb)
    build_params = cagra.IndexParams(
        metric='sqeuclidean',
        graph_degree=args.graph_degree,
        intermediate_graph_degree=args.intermediate_graph_degree,
        build_algo=args.build_algo,
    )

    t0 = time.perf_counter()
    with PeakMemorySampler(sample_gpu=True) as build_mem:
        index = cagra.build(build_params, d_xb)
    build_seconds = time.perf_counter() - t0
    build_peak_rss_kb = max(build_mem.peak_rss_kb, current_maxrss_kb())
    build_peak_gpu_used_bytes = build_mem.peak_gpu_used_bytes
    print(
        f"[cagra] build_seconds={build_seconds:.6f} "
        f"build_peak_rss_kb={build_peak_rss_kb} "
        f"build_peak_gpu_used_bytes={build_peak_gpu_used_bytes}"
    )

    rows: list[dict[str, object]] = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for batch_size in args.batch_sizes:
        for itopk_size in args.itopk_sizes:
            for search_width in args.search_widths:
                distances, indices, search_seconds = search_cagra(
                    index=index,
                    queries=xq,
                    topk=args.topk,
                    batch_size=batch_size,
                    itopk_size=itopk_size,
                    search_width=search_width,
                    algo=args.search_algo,
                )
                if gt_dist_path:
                    recall = threshold_recall_at_k(distances, gt_dist, args.topk)
                else:
                    recall = overlap_recall_at_k(indices, gt, args.topk)
                qps = len(xq) / search_seconds if search_seconds > 0 else 0.0
                row = {
                    "system": "CAGRA",
                    "dataset": "SIFT",
                    "scale": scale,
                    "n_vectors": int(len(xb)),
                    "n_queries": int(len(xq)),
                    "dim": int(dim),
                    "batch_size": int(batch_size),
                    "itopk_size": int(itopk_size),
                    "search_width": int(search_width),
                    "topk": int(args.topk),
                    "graph_degree": int(args.graph_degree),
                    "intermediate_graph_degree": int(args.intermediate_graph_degree),
                    "build_algo": args.build_algo,
                    "search_algo": args.search_algo,
                    "base_path": str(base_path),
                    "query_path": str(query_path),
                    "gt_idx_path": str(gt_idx_path),
                    "gt_dist_path": str(gt_dist_path) if gt_dist_path else "",
                    "run_config_json": run_config_json,
                    "build_seconds": float(build_seconds),
                    "build_peak_rss_kb": int(build_peak_rss_kb),
                    "build_peak_rss_gib": float(build_peak_rss_kb) / 1024.0 / 1024.0,
                    "build_peak_gpu_used_bytes": int(build_peak_gpu_used_bytes),
                    "build_peak_gpu_used_gib": float(build_peak_gpu_used_bytes) / 1024.0 / 1024.0 / 1024.0,
                    "search_seconds": float(search_seconds),
                    "qps": float(qps),
                    "recall_at_k": float(recall),
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
                rows.append(row)
                np.savez_compressed(
                    args.out_dir / f"cagra_sift{scale.lower()}_bs{batch_size}_itopk{itopk_size}_sw{search_width}_{timestamp}.npz",
                    indices=indices.astype(np.int64),
                    distances=distances.astype(np.float32),
                )
                write_csv(args.out_dir / f"cagra_{scale.lower()}_{timestamp}.csv", rows)

    write_csv(args.out_dir / f"cagra_{scale.lower()}_latest.csv", rows)
    print(f"[cagra] wrote {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
