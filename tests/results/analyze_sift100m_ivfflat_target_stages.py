#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def latest_raw(raw_dir: Path, method: str) -> Path | None:
    matches = sorted(raw_dir.glob(f'ivfflat_sift100m_{method}_*.csv'))
    matches = [p for p in matches if p.stat().st_size > 0]
    return matches[-1] if matches else None


def f(row, key, default=0.0):
    value = row.get(key, '')
    if value is None or value == '':
        return default
    return float(value)


def load_insitu(path: Path):
    out = {}
    with path.open(newline='') as fh:
        for row in csv.DictReader(fh):
            bs = int(f(row, 'batch_size'))
            nprobe = int(f(row, 'n_probes'))
            topk = int(f(row, 'topk'))
            gpu_ms = f(row, 'gpu_ms')
            qps = bs * 1000.0 / gpu_ms if gpu_ms > 0 else 0.0
            out[(bs, nprobe, topk)] = {
                'qps': qps,
                'recall': f(row, 'recall'),
                'total': gpu_ms,
                'query': f(row, 'query_preprocess_ms'),
                'coarse': f(row, 'coarse_search_ms'),
                'metadata': f(row, 'probe_metadata_ms'),
                'fine': f(row, 'cpu_fine_ms'),
                'coarse_stage1': f(row, 'coarse_stage1_ms'),
                'coarse_gemm': f(row, 'coarse_gemm_ms'),
                'coarse_topk': f(row, 'coarse_topk_ms'),
                'coarse_d2h': f(row, 'coarse_d2h_ms'),
                'fine_scan': f(row, 'cpu_fine_scan_ms'),
                'fine_merge': f(row, 'cpu_fine_merge_ms'),
                'fine_task': f(row, 'cpu_fine_task_build_ms'),
            }
    return out


def norm_target(row, key, bs):
    nq = f(row, 'nq') or 10000.0
    return f(row, key) * bs / nq


def load_target(path: Path, method: str, system: str, dataset: str, nlist: int):
    out = {}
    with path.open(newline='', encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            row_dataset = (row.get('dataset') or row.get('scale') or '').lower()
            if row_dataset != dataset.lower():
                continue
            if (row.get('method') or '') != method:
                continue
            if (row.get('system') or '') != system:
                continue
            if int(f(row, 'nlist')) != nlist:
                continue
            if int(f(row, 'topk')) != 10:
                continue
            qps = f(row, 'qps')
            recall = f(row, 'recall10')
            if qps <= 0 or recall <= 0:
                continue
            bs = int(f(row, 'batch_size'))
            key = (bs, int(f(row, 'nprobe')), 10)
            item = {
                'qps': qps,
                'recall': recall,
                'total': bs * 1000.0 / qps,
                'coarse': norm_target(row, 'coarse_ms', bs),
                'fine': norm_target(row, 'fine_ms', bs),
                'h2d': norm_target(row, 'h2d_ms', bs),
                'd2h': norm_target(row, 'd2h_ms', bs),
            }
            if key not in out or qps > out[key]['qps']:
                out[key] = item
    return out


def summarize(insitu, target):
    worse = []
    for key in sorted(set(insitu) & set(target)):
        got = insitu[key]
        ref = target[key]
        qps_delta = got['qps'] / ref['qps'] - 1.0
        if qps_delta >= 0:
            continue
        stages = {
            'coarse': got['coarse'] - ref['coarse'],
            'fine': got['fine'] - ref['fine'],
            'metadata': got['metadata'],
            'query': got['query'],
        }
        main = max(stages, key=stages.get)
        worse.append((key, qps_delta, got, ref, stages, main))

    print(f'numa_off slower than target: {len(worse)} points')
    by_bs = defaultdict(list)
    for item in worse:
        by_bs[item[0][0]].append(item)

    for bs in sorted(by_bs):
        rows = by_bs[bs]
        avg = lambda fn: sum(fn(row) for row in rows) / len(rows)
        main_counts = defaultdict(int)
        for row in rows:
            main_counts[row[5]] += 1
        print(
            f'BS {bs}: points={len(rows)} '
            f'avg_qps_delta={avg(lambda x: x[1]) * 100:+.2f}% '
            f'avg_total_delta={avg(lambda x: x[2]["total"] - x[3]["total"]):+.4f}ms '
            f'avg_coarse_delta={avg(lambda x: x[4]["coarse"]):+.4f}ms '
            f'avg_fine_delta={avg(lambda x: x[4]["fine"]):+.4f}ms '
            f'avg_metadata={avg(lambda x: x[4]["metadata"]):.4f}ms '
            f'main={dict(main_counts)}'
        )

    if worse:
        print('\nDETAIL')
    for key, qps_delta, got, ref, stages, main in worse:
        print(
            f'bs={key[0]:<4} nprobe={key[1]:<3} '
            f'qps_delta={qps_delta * 100:+.2f}% main={main:<8} '
            f'total_delta={got["total"] - ref["total"]:+.4f}ms '
            f'coarse_delta={stages["coarse"]:+.4f} '
            f'fine_delta={stages["fine"]:+.4f} '
            f'metadata={stages["metadata"]:.4f} '
            f'query={stages["query"]:.4f} '
            f'insitu_qps={got["qps"]:.1f} target_qps={ref["qps"]:.1f}'
        )


def main():
    parser = argparse.ArgumentParser(description='Analyze SIFT100M numa_off vs target slow points by stage.')
    parser.add_argument('--raw-dir', type=Path, default=Path('tests/results/sift100m_ivfflat/raw_csv'))
    parser.add_argument('--numa-off', type=Path, default=None)
    parser.add_argument('--target', type=Path, default=Path('tests/results/target/fulltrain100m_latest_all_results.csv'))
    parser.add_argument('--target-method', default='Exact-CPU')
    parser.add_argument('--target-system', default='ivftensor-v3-u8-touched-pipeline')
    parser.add_argument('--dataset', default='sift100m')
    parser.add_argument('--nlist', type=int, default=131072)
    args = parser.parse_args()

    numa_off = args.numa_off or latest_raw(args.raw_dir, 'numa_off')
    if not numa_off:
        raise RuntimeError(f'no numa_off raw csv found in {args.raw_dir}')
    insitu = load_insitu(numa_off)
    target = load_target(args.target, args.target_method, args.target_system, args.dataset, args.nlist)
    summarize(insitu, target)


if __name__ == '__main__':
    main()
