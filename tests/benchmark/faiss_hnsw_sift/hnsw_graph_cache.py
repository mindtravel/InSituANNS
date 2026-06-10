from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np


ReadVectorsFn = Callable[[Path, int | None, int], np.ndarray]
ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class HnswIndexSpec:
    dim: int
    n_vectors: int
    m: int
    ef_construction: int
    metric: str = "L2"


@dataclass(frozen=True)
class HnswGraphCacheMetadata:
    format: str
    dim: int
    n_vectors: int
    m: int
    ef_construction: int
    metric: str
    faiss_version: str

    @classmethod
    def from_spec(cls, spec: HnswIndexSpec, faiss_version: str) -> "HnswGraphCacheMetadata":
        return cls(
            format="faiss_hnsw_graph_only_v1",
            dim=spec.dim,
            n_vectors=spec.n_vectors,
            m=spec.m,
            ef_construction=spec.ef_construction,
            metric=spec.metric,
            faiss_version=faiss_version,
        )


def graph_cache_metadata_path(index_path: Path) -> Path:
    return index_path.with_suffix(index_path.suffix + ".json")


def _faiss_version(faiss_module) -> str:
    return str(getattr(faiss_module, "__version__", "unknown"))


def create_hnsw_index(faiss_module, spec: HnswIndexSpec):
    if spec.metric != "L2":
        raise ValueError(f"unsupported HNSW metric for this benchmark: {spec.metric}")
    index = faiss_module.IndexHNSWFlat(spec.dim, spec.m, faiss_module.METRIC_L2)
    index.hnsw.efConstruction = spec.ef_construction
    return index


def add_base_vectors(
    index,
    base_path: Path,
    n_vectors: int,
    chunk_size: int,
    read_vectors: ReadVectorsFn,
    *,
    add_to_storage_only: bool,
    progress: ProgressFn | None = None,
) -> int:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    added = 0
    target = index.storage if add_to_storage_only else index
    while added < n_vectors:
        chunk_n = min(chunk_size, n_vectors - added)
        xb_chunk = read_vectors(base_path, chunk_n, added)
        if len(xb_chunk) == 0:
            raise ValueError(f"{base_path}: no vectors read at offset {added}; expected {n_vectors} total")
        target.add(xb_chunk)
        added += len(xb_chunk)
        if progress is not None:
            progress(added, n_vectors)
        del xb_chunk
        gc.collect()
    return added


def write_graph_only_index(faiss_module, index, cache_path: Path, spec: HnswIndexSpec) -> HnswGraphCacheMetadata:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = HnswGraphCacheMetadata.from_spec(spec, _faiss_version(faiss_module))

    # FAISS serializes IndexHNSWFlat.storage with the graph. Resetting storage
    # leaves ntotal and HNSW adjacency intact, producing a graph-only cache.
    index.storage.reset()
    faiss_module.write_index(index, str(cache_path))
    graph_cache_metadata_path(cache_path).write_text(
        json.dumps(asdict(metadata), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def read_graph_only_index(faiss_module, cache_path: Path, expected: HnswIndexSpec):
    if not cache_path.is_file():
        raise FileNotFoundError(f"HNSW graph cache not found: {cache_path}")

    index = faiss_module.read_index(str(cache_path))
    validate_graph_index(index, expected, cache_path)
    if index.storage.ntotal != 0:
        index.storage.reset()
    return index


def validate_graph_index(index, expected: HnswIndexSpec, cache_path: Path) -> None:
    actual_dim = int(index.d)
    actual_n = int(index.ntotal)
    if actual_dim != expected.dim:
        raise ValueError(f"{cache_path}: dim mismatch, cache={actual_dim} expected={expected.dim}")
    if actual_n != expected.n_vectors:
        raise ValueError(f"{cache_path}: n_vectors mismatch, cache={actual_n} expected={expected.n_vectors}")

    meta_path = graph_cache_metadata_path(cache_path)
    if not meta_path.is_file():
        return

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("format") != "faiss_hnsw_graph_only_v1":
        raise ValueError(f"{meta_path}: unsupported graph cache metadata format: {metadata.get('format')}")
    if int(metadata.get("m", expected.m)) != expected.m:
        raise ValueError(f"{meta_path}: M mismatch, cache={metadata.get('m')} expected={expected.m}")
    if int(metadata.get("ef_construction", expected.ef_construction)) != expected.ef_construction:
        raise ValueError(
            f"{meta_path}: ef_construction mismatch, "
            f"cache={metadata.get('ef_construction')} expected={expected.ef_construction}"
        )
