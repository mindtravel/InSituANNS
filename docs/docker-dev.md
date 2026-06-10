# InSituANN Docker Development

## Goal

This setup standardizes server-side development for InSituANN:

- CUDA toolkit lives in the container
- RAPIDS/cuVS/Python live in the conda env inside the container
- source code and datasets stay on the host and are mounted into the container

The host only needs:

- NVIDIA driver
- Docker
- NVIDIA Container Toolkit
- dataset and output directories under `/data`

## Access Model

Recommended model:

- developers do not log into the server with a shared sudo-capable account
- each developer gets an ordinary Linux account
- development happens inside the Docker container
- host-side permissions are limited to:
  - Docker usage
  - read/write access to the project workspace
  - read access to raw datasets
  - read/write access to cache/output directories only if required

In practice, the administrator should provision:

1. a personal Linux account for each developer
2. membership in the `docker` group
3. a workspace directory, for example:
   - `/home/<user>/work/InSituANN`
4. dataset/output mounts with explicit permissions:
   - `/data/raw_dataset` as read-only if possible
   - `/data/dataset/pq_cache` read/write if the user needs to build PQ cache

Example host-side setup:

```bash
sudo useradd -m -s /bin/bash <user>
sudo usermod -aG docker <user>
sudo mkdir -p /home/<user>/work
sudo chown -R <user>:<user> /home/<user>/work
```

The user should re-login once after being added to the `docker` group.

## Build the image

```bash
cd /home/diy/lzx/InSituANN
bash scripts/dev/docker-build.sh
```

Optional:

```bash
INSITUANN_DOCKER_IMAGE=insituann:cuda126-dev bash scripts/dev/docker-build.sh
```

## Start a dev shell

```bash
cd /home/diy/lzx/InSituANN
bash scripts/dev/docker-shell.sh
```

This mounts:

- repo: `/workspace/InSituANN`
- host `/data`: `/data`

The container runs with your current UID/GID to avoid root-owned build artifacts.
Container build output is isolated in host-side `build-docker/`, mounted at
`/workspace/InSituANN/build`, so host-side `build/` caches do not leak into the container.

Optional:

```bash
INSITUANN_DOCKER_BUILD_ROOT=/your/writable/build-dir bash scripts/dev/docker-shell.sh
```

## What the administrator gives to a developer

The administrator only needs to give the developer:

1. a normal Linux username/password or SSH key
2. Docker permission via the `docker` group
3. the repository URL
4. the workspace path convention
5. the dataset root path if different from `/data`

The administrator does not need to give:

- sudo
- root shell
- direct installation responsibility for CUDA/Python dependencies inside the host user account

## What the developer runs

After logging in with their own account:

```bash
mkdir -p ~/work
cd ~/work
git clone <repo-url> InSituANN
cd InSituANN
bash scripts/dev/docker-build.sh
bash scripts/dev/docker-shell.sh
```

Inside the container:

```bash
source scripts/env/activate_insituann_conda.sh
cmake -S . -B build
cmake --build build -j
```

If the dataset root is not `/data`:

```bash
INSITUANN_DOCKER_DATA_ROOT=/your/data/root bash scripts/dev/docker-shell.sh
```

If the developer wants a custom container build directory:

```bash
INSITUANN_DOCKER_BUILD_ROOT=~/work/InSituANN/build-docker-userA \
  bash scripts/dev/docker-shell.sh
```

## Build inside container

```bash
source scripts/env/activate_insituann_conda.sh
cmake -S . -B build
cmake --build build -j
```

## Docker Compose

```bash
cd /home/diy/lzx/InSituANN/docker
UID=$(id -u) GID=$(id -g) docker compose -f docker-compose.dev.yml run --rm insituann-dev
```

## Recommended team workflow

1. Keep host environments clean. Do not install project dependencies directly on the server.
2. Mount the shared dataset/cache directories from host `/data`.
3. Let each developer keep a separate build directory if needed, such as `build-$USER`.
4. Run profiling tools from inside the container only after confirming the host grants the required permissions.
5. Do not share a single sudo-capable Unix account for day-to-day development.

## Notes

- This image expects CUDA toolkit path `/usr/local/cuda-12.6`.
- RAPIDS/cuVS versions are pinned in `docker/environment.yml`.
- Docker image/container storage location is a daemon setting, not a per-command flag.
  If your server wants Docker data under `/home/docker/containers`, configure the host daemon:

```json
{
  "data-root": "/home/docker/containers"
}
```

Typical host-side steps:

```bash
sudo mkdir -p /home/docker/containers
sudo tee /etc/docker/daemon.json >/dev/null <<'EOF'
{
  "data-root": "/home/docker/containers"
}
EOF
sudo systemctl restart docker
```

After that, `docker build` / `docker run` will automatically use that location. The project scripts do not need a special image-path argument.
- If the host dataset root is not `/data`, set:

```bash
INSITUANN_DOCKER_DATA_ROOT=/your/data/root bash scripts/dev/docker-shell.sh
```
