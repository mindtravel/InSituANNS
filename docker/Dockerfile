FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC
ENV INSITUANN_CUDA_ROOT=/usr/local/cuda-12.6

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    gcc-10 \
    g++-10 \
    git \
    ninja-build \
    pkg-config \
    wget \
    && rm -rf /var/lib/apt/lists/*

RUN wget -qO /tmp/miniconda.sh \
      https://repo.anaconda.com/miniconda/Miniconda3-py310_24.11.1-0-Linux-x86_64.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm -f /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:${PATH}

COPY docker/environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml && \
    conda clean -afy

COPY docker/entrypoint.sh /opt/insituann/entrypoint.sh
RUN chmod +x /opt/insituann/entrypoint.sh

WORKDIR /workspace/InSituANN

ENTRYPOINT ["/opt/insituann/entrypoint.sh"]
CMD ["bash"]

