#!/bin/bash
# 创建包含 RAPIDS/cuVS 的 Conda 环境

conda create -n insituann -c rapidsai -c conda-forge -c nvidia \
    raft-dask=24.12 \
    libcuvs=24.12 \
    cuvs=24.12 \
    rmm=24.12 \
    python=3.10 \
    cmake \
    -y

echo "环境创建完成: conda activate insituann"
echo "项目固定使用 CUDA 12.6: /usr/local/cuda-12.6"
