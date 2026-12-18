# NoctNode CUDA

CUDA 13.2.1 development tools, nvcc and Python 3.12 on Ubuntu 24.04. Run with a compatible NVIDIA driver and NVIDIA Container Toolkit for GPU access. The published image targets Linux on x86-64.

## Run

```sh
docker run --rm --gpus all ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2 nvcc --version
```

## Build locally

```sh
docker build --platform linux/amd64 -t noctnode-cuda:local .
```

## Publish

Publishing from this repository requires **Write** access for its GitHub Actions workflow on the matching GHCR package. You can build locally without this permission.

Prepend a version to `versions` in [template.json](template.json) with a new tag and its hardware requirements, update the example above and run **Publish image** from the Actions tab on `main`. The workflow checks the version before publishing. Existing versions are kept for reproducible deployments.
