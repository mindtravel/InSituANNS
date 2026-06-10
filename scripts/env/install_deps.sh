#!/bin/bash
# 安装系统依赖

set -e

# GCC/G++ 10 + CMake
sudo apt-get update
sudo apt-get install -y gcc-10 g++-10 cmake wget

# CUDA 12.6
CUDA_URL="https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_560.35.05_linux.run"
if [ ! -d "/usr/local/cuda-12.6" ]; then
    wget -q $CUDA_URL -O /tmp/cuda.run
    sudo sh /tmp/cuda.run --silent --toolkit --installpath=/usr/local/cuda-12.6
    rm /tmp/cuda.run
fi

echo "依赖安装完成"
echo "项目固定使用 CUDA 12.6"
echo "请添加环境变量: export INSITUANN_CUDA_ROOT=/usr/local/cuda-12.6"
echo "请添加环境变量: export PATH=/usr/local/cuda-12.6/bin:\$PATH"
