from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SIFT_ROOT_ENV = "INSITUANN_SIFT_ROOT"
DEEP_ROOT_ENV = "INSITUANN_DEEP1B_ROOT"
SPACEV_ROOT_ENV = "INSITUANN_SPACEV_ROOT"

DEFAULT_SIFT_ROOT = Path("/workspace/sift1b")
DEFAULT_DEEP_ROOT = Path("/workspace/data/deep1b")
DEFAULT_SPACEV_ROOT = Path("/workspace/data/spacev")

SUPPORTED_DATASETS = ("sift", "deep", "spacev")
_NUMERIC_SCALE_N = {
    "1M": 1_000_000,
    "10M": 10_000_000,
    "100M": 100_000_000,
}


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    label: str
    root_env: str
    default_root: Path
    base_1b_filename: str
    query_filename: str
    gt_prefix: str
    gt_dist_env_prefix: str


DATASET_CONFIGS = {
    "sift": DatasetConfig(
        name="sift",
        label="SIFT",
        root_env=SIFT_ROOT_ENV,
        default_root=DEFAULT_SIFT_ROOT,
        base_1b_filename="base_1b.bin",
        query_filename="query.bin",
        gt_prefix="groundtruth_",
        gt_dist_env_prefix="INSITUANN_SIFT_GT_DIST",
    ),
    "deep": DatasetConfig(
        name="deep",
        label="DEEP",
        root_env=DEEP_ROOT_ENV,
        default_root=DEFAULT_DEEP_ROOT,
        base_1b_filename="base_1b.fbin",
        query_filename="query.fbin",
        gt_prefix="groundtruth_deep",
        gt_dist_env_prefix="INSITUANN_DEEP_GT_DIST",
    ),
    "spacev": DatasetConfig(
        name="spacev",
        label="SPACEV",
        root_env=SPACEV_ROOT_ENV,
        default_root=DEFAULT_SPACEV_ROOT,
        base_1b_filename="base_1b.bin",
        query_filename="query.bin",
        gt_prefix="groundtruth_spacev",
        gt_dist_env_prefix="INSITUANN_SPACEV_GT_DIST",
    ),
}


def normalize_dataset(dataset: str) -> str:
    value = dataset.lower()
    if value not in DATASET_CONFIGS:
        raise ValueError(f"unsupported dataset: {dataset}")
    return value


def normalize_scale(scale: str) -> str:
    value = scale.upper()
    if value == "1000M":
        return "1B"
    if value not in ("1M", "10M", "100M", "1B"):
        raise ValueError(f"unsupported scale: {scale}")
    return value


def scale_token(scale: str) -> str:
    return normalize_scale(scale).lower()


def dataset_config(dataset: str) -> DatasetConfig:
    return DATASET_CONFIGS[normalize_dataset(dataset)]


def dataset_root(dataset: str) -> Path:
    cfg = dataset_config(dataset)
    return Path(os.environ.get(cfg.root_env, str(cfg.default_root)))


def default_base_path(dataset: str) -> Path:
    cfg = dataset_config(dataset)
    env_name = f"INSITUANN_{cfg.name.upper()}_BASE_1B"
    return Path(os.environ.get(env_name, str(dataset_root(dataset) / cfg.base_1b_filename)))


def default_query_path(dataset: str) -> Path:
    cfg = dataset_config(dataset)
    env_name = f"INSITUANN_{cfg.name.upper()}_QUERY"
    return Path(os.environ.get(env_name, str(dataset_root(dataset) / cfg.query_filename)))


def _gt_candidates(dataset: str, scale: str) -> list[Path]:
    cfg = dataset_config(dataset)
    root = dataset_root(dataset)
    token = scale_token(scale)
    if cfg.name == "sift":
        exact = root / f"{cfg.gt_prefix}{token}.bin"
    else:
        exact = root / f"{cfg.gt_prefix}{token}.bin"
    candidates = [exact]
    if token == "1m":
        candidates.extend([
            root / f"{cfg.gt_prefix}10m.bin",
            root / f"{cfg.gt_prefix}100m.bin",
            root / f"{cfg.gt_prefix}1b.bin",
        ])
    return candidates


def default_gt_idx_path(dataset: str, scale: str) -> Path:
    cfg = dataset_config(dataset)
    suffix = normalize_scale(scale)
    env_name = f"INSITUANN_{cfg.name.upper()}_GT_{suffix}"
    if env_name in os.environ:
        return Path(os.environ[env_name])
    for candidate in _gt_candidates(dataset, scale):
        if candidate.exists():
            return candidate
    return _gt_candidates(dataset, scale)[0]


def default_gt_dist_path(dataset: str, scale: str) -> Path | None:
    cfg = dataset_config(dataset)
    suffix = normalize_scale(scale)
    value = os.environ.get(f"{cfg.gt_dist_env_prefix}_{suffix}")
    return Path(value) if value else None


def vector_file_total(path: Path) -> int:
    if path.suffix in {".bin", ".fbin"}:
        with path.open("rb") as f:
            total = struct.unpack("I", f.read(4))[0]
        return int(total)
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    item_size = 4 + dim
    return path.stat().st_size // item_size


def default_n_vectors(dataset: str, scale: str, base_path: Path) -> int:
    normalized = normalize_scale(scale)
    if normalized in _NUMERIC_SCALE_N:
        return _NUMERIC_SCALE_N[normalized]
    return vector_file_total(base_path)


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


def read_fbin_vectors(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    with path.open("rb") as f:
        n_total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if n is None:
        n = n_total - offset
    n = min(n, n_total - offset)
    raw = np.memmap(path, dtype=np.float32, mode="r", offset=8 + offset * dim * 4, shape=(n, dim))
    return np.ascontiguousarray(raw, dtype=np.float32)


def read_vectors_auto(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    if path.suffix == ".fbin":
        return read_fbin_vectors(path, n=n, offset=offset)
    if path.suffix == ".bin":
        return read_u8bin(path, n=n, offset=offset)
    return read_bvecs(path, n=n, offset=offset)


def read_ibin(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.int32, mode="r", offset=8, shape=(total, dim))
    return np.asarray(raw, dtype=np.int64)


def read_fbin_matrix(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        total = struct.unpack("I", f.read(4))[0]
        dim = struct.unpack("I", f.read(4))[0]
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(total, dim))
    return np.asarray(raw, dtype=np.float32)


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


def read_gt_indices_auto(path: Path, max_rows: int | None = None) -> np.ndarray:
    if path.suffix == ".bin":
        return read_ibin(path, max_rows=max_rows)
    return read_ivecs(path, max_rows=max_rows)


def read_gt_dist_auto(path: Path, max_rows: int | None = None) -> np.ndarray:
    if path.suffix in {".bin", ".fbin"}:
        return read_fbin_matrix(path, max_rows=max_rows)
    return read_fvecs(path, max_rows=max_rows)
