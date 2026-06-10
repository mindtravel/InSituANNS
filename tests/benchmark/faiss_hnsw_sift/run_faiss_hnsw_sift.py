#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
import threading
import resource
from pathlib import Path

import numpy as np

from benchmark_datasets import (
    SUPPORTED_DATASETS,
    dataset_config,
    default_base_path as dataset_default_base_path,
    default_gt_dist_path as dataset_default_gt_dist_path,
    default_gt_idx_path as dataset_default_gt_idx_path,
    default_n_vectors as dataset_default_n_vectors,
    default_query_path as dataset_default_query_path,
    normalize_dataset,
    normalize_scale,
    read_gt_dist_auto as dataset_read_gt_dist_auto,
    read_gt_indices_auto as dataset_read_gt_indices_auto,
    read_vectors_auto as dataset_read_vectors_auto,
)
from hnsw_graph_cache import (
    HnswIndexSpec,
    add_base_vectors,
    create_hnsw_index,
    read_graph_only_index,
    write_graph_only_index,
)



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



def default_graph_cache_path(out_dir: Path, dataset: str, scale: str, n_vectors: int, m: int, ef_construction: int) -> Path:
    return out_dir / f"faiss_hnsw_{dataset}{scale.lower()}_n{n_vectors}_M{m}_efC{ef_construction}.graph.faiss"


def main() -> None:
    import faiss

    parser = argparse.ArgumentParser(description="Faiss HNSW benchmark on billion-scale dataset subsets")
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--out-dir", type=Path, default=repo_root / "bishe/01_experiments/raw_results/faiss_hnsw")
    parser.add_argument("--dataset", type=str, default="sift", choices=SUPPORTED_DATASETS)
    parser.add_argument("--scale", type=str, default="1M")
    parser.add_argument("--base-path", type=Path, default=None)
    parser.add_argument("--query-path", type=Path, default=None)
    parser.add_argument("--gt-idx-path", type=Path, default=None)
    parser.add_argument("--gt-dist-path", type=Path, default=None)
    parser.add_argument("--n-vectors", type=int, default=None)
    parser.add_argument("--build-chunk-size", type=int, default=1_000_000)
    parser.add_argument("--max-queries", type=int, default=10_000)
    parser.add_argument("--batch-sizes", type=int, nargs='+', default=[8, 32, 256, 2048])
    parser.add_argument("--ef-search", type=int, nargs='+', default=[16, 32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument(
        "--graph-cache-path",
        type=Path,
        default=None,
        help="Path for a FAISS HNSW graph-only cache. Used with --reuse-graph-cache or --save-graph-cache.",
    )
    parser.add_argument(
        "--reuse-graph-cache",
        action="store_true",
        help="Load the HNSW graph from --graph-cache-path when it exists, then attach base vectors without rebuilding links.",
    )
    parser.add_argument(
        "--require-graph-cache",
        action="store_true",
        help="Require --graph-cache-path to exist; fail instead of rebuilding when it is missing.",
    )
    parser.add_argument(
        "--save-graph-cache",
        action="store_true",
        help="After the benchmark, write a graph-only FAISS cache with storage vectors removed.",
    )
    args = parser.parse_args()

    dataset = normalize_dataset(args.dataset)
    dataset_label = dataset_config(dataset).label
    scale = normalize_scale(args.scale)

    base_path = args.base_path or dataset_default_base_path(dataset)
    query_path = args.query_path or dataset_default_query_path(dataset)
    gt_idx_path = args.gt_idx_path or dataset_default_gt_idx_path(dataset, scale)
    gt_dist_path = args.gt_dist_path or dataset_default_gt_dist_path(dataset, scale)
    n_vectors = args.n_vectors or dataset_default_n_vectors(dataset, scale, base_path)
    graph_cache_path = args.graph_cache_path
    if graph_cache_path is None and (args.reuse_graph_cache or args.require_graph_cache or args.save_graph_cache):
        graph_cache_path = default_graph_cache_path(args.out_dir, dataset, scale, n_vectors, args.M, args.ef_construction)
    run_config_json = args_to_json(args)

    xq = dataset_read_vectors_auto(query_path, args.max_queries)
    gt = dataset_read_gt_indices_auto(gt_idx_path, len(xq))
    gt_dist = dataset_read_gt_dist_auto(gt_dist_path, len(xq)) if gt_dist_path else gt.astype(np.float32)
    if len(gt) < len(xq):
        xq = xq[: len(gt)]
        gt_dist = gt_dist[: len(gt)]
    if args.gt_idx_path is None and scale == "1M" and dataset in {"deep", "spacev"} and "1m" not in gt_idx_path.name.lower():
        print(
            f"[faiss-hnsw] warning: {dataset_label} has no default 1M groundtruth; "
            f"using {gt_idx_path.name} for smoke validation only",
            flush=True,
        )

    probe = dataset_read_vectors_auto(base_path, 1)
    dim = probe.shape[1]
    del probe

    print(f"[faiss-hnsw] dataset={dataset_label} scale={scale} base={base_path} query={query_path} gt={gt_idx_path}")
    print(
        f"[faiss-hnsw] n_vectors={n_vectors} n_queries={len(xq)} dim={dim} "
        f"M={args.M} efC={args.ef_construction} build_chunk_size={args.build_chunk_size}"
    )
    if graph_cache_path:
        print(f"[faiss-hnsw] graph_cache={graph_cache_path}")

    spec = HnswIndexSpec(
        dim=dim,
        n_vectors=n_vectors,
        m=args.M,
        ef_construction=args.ef_construction,
    )
    use_cache = bool(graph_cache_path and (args.reuse_graph_cache or args.require_graph_cache) and graph_cache_path.exists())
    if args.require_graph_cache and not use_cache:
        raise FileNotFoundError(f"--require-graph-cache was set but cache is missing: {graph_cache_path}")

    graph_load_seconds = 0.0
    vector_attach_seconds = 0.0
    build_seconds = 0.0
    graph_cache_mode = "none"

    def print_progress(label: str):
        def _progress(added: int, total: int) -> None:
            print(
                f"[faiss-hnsw] {label}_added={added}/{total} "
                f"rss_kb={PeakMemorySampler.current_rss_kb()}",
                flush=True,
            )

        return _progress

    t0 = time.perf_counter()
    with PeakMemorySampler(sample_gpu=False) as build_mem:
        if use_cache:
            graph_cache_mode = "reused"
            load_t0 = time.perf_counter()
            index = read_graph_only_index(faiss, graph_cache_path, spec)
            graph_load_seconds = time.perf_counter() - load_t0
            attach_t0 = time.perf_counter()
            add_base_vectors(
                index,
                base_path,
                n_vectors,
                args.build_chunk_size,
                dataset_read_vectors_auto,
                add_to_storage_only=True,
                progress=print_progress("attach"),
            )
            vector_attach_seconds = time.perf_counter() - attach_t0
        else:
            graph_cache_mode = "built"
            index = create_hnsw_index(faiss, spec)
            add_base_vectors(
                index,
                base_path,
                n_vectors,
                args.build_chunk_size,
                dataset_read_vectors_auto,
                add_to_storage_only=False,
                progress=print_progress("build"),
            )
            build_seconds = time.perf_counter() - t0

    build_peak_rss_kb = max(build_mem.peak_rss_kb, current_maxrss_kb())
    build_peak_gpu_used_bytes = 0
    print(
        f"[faiss-hnsw] graph_cache_mode={graph_cache_mode} "
        f"build_seconds={build_seconds:.6f} "
        f"graph_load_seconds={graph_load_seconds:.6f} "
        f"vector_attach_seconds={vector_attach_seconds:.6f} "
        f"build_peak_rss_kb={build_peak_rss_kb}"
    )

    rows: list[dict[str, object]] = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for batch_size in args.batch_sizes:
        for ef_search in args.ef_search:
            index.hnsw.efSearch = ef_search
            for repeat in range(args.repeats):
                all_d = []
                all_i = []
                t0 = time.perf_counter()
                for start in range(0, len(xq), batch_size):
                    d, i = index.search(xq[start : start + batch_size], args.topk)
                    all_d.append(d)
                    all_i.append(i)
                search_seconds = time.perf_counter() - t0
                distances = np.vstack(all_d)
                indices = np.vstack(all_i)
                if gt_dist_path:
                    recall = threshold_recall_at_k(distances, gt_dist, args.topk)
                else:
                    recall = overlap_recall_at_k(indices, gt, args.topk)
                qps = len(xq) / search_seconds if search_seconds > 0 else 0.0
                row = {
                    "system": "Faiss-HNSW",
                    "dataset": dataset_label,
                    "scale": scale,
                    "n_vectors": int(n_vectors),
                    "n_queries": int(len(xq)),
                    "dim": int(dim),
                    "batch_size": int(batch_size),
                    "ef_search": int(ef_search),
                    "repeat": int(repeat),
                    "topk": int(args.topk),
                    "M": int(args.M),
                    "ef_construction": int(args.ef_construction),
                    "base_path": str(base_path),
                    "query_path": str(query_path),
                    "gt_idx_path": str(gt_idx_path),
                    "gt_dist_path": str(gt_dist_path) if gt_dist_path else "",
                    "graph_cache_path": str(graph_cache_path) if graph_cache_path else "",
                    "graph_cache_mode": graph_cache_mode,
                    "run_config_json": run_config_json,
                    "build_seconds": float(build_seconds),
                    "graph_load_seconds": float(graph_load_seconds),
                    "vector_attach_seconds": float(vector_attach_seconds),
                    "build_peak_rss_kb": int(build_peak_rss_kb),
                    "build_peak_rss_gib": float(build_peak_rss_kb) / 1024.0 / 1024.0,
                    "build_peak_gpu_used_bytes": int(build_peak_gpu_used_bytes),
                    "build_peak_gpu_used_gib": 0.0,
                    "search_seconds": float(search_seconds),
                    "qps": float(qps),
                    "recall_at_k": float(recall),
                }
                print(json.dumps(row, ensure_ascii=False), flush=True)
                rows.append(row)
                np.savez_compressed(
                    args.out_dir / f"faiss_hnsw_{dataset}{scale.lower()}_bs{batch_size}_ef{ef_search}_rep{repeat}_{timestamp}.npz",
                    indices=indices.astype(np.int64),
                    distances=distances.astype(np.float32),
                )
                write_csv(args.out_dir / f"faiss_hnsw_{dataset}_{scale.lower()}_{timestamp}.csv", rows)

    write_csv(args.out_dir / f"faiss_hnsw_{dataset}_{scale.lower()}_latest.csv", rows)
    if args.save_graph_cache:
        if graph_cache_path is None:
            raise ValueError("--save-graph-cache requires --graph-cache-path or cache-related defaults")
        cache_t0 = time.perf_counter()
        write_graph_only_index(faiss, index, graph_cache_path, spec)
        print(
            f"[faiss-hnsw] saved graph-only cache to {graph_cache_path} "
            f"seconds={time.perf_counter() - cache_t0:.6f}",
            flush=True,
        )
    print(f"[faiss-hnsw] wrote {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
