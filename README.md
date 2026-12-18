<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">Compile and run CUDA C++ with the CUDA 13.2.1 developer toolkit.</p>

<p align="center">
  <a href="https://console.noctnode.com/instances/new?kind=gpu">Create instance</a> ·
  <a href="https://github.com/Lumina55-AI/noctnode-cuda/pkgs/container/noctnode-cuda">GHCR</a> ·
  <a href="https://docs.noctnode.com/en/guide/environments">Guide</a> ·
  <a href="./README.zh-CN.md">简体中文</a>
</p>

Choose CUDA for custom kernels, native extensions, and projects that pin their own GPU libraries. If you want to import `torch` immediately, choose [NoctNode PyTorch](https://github.com/Lumina55-AI/noctnode-pytorch) instead.

| Environment | Included in this release |
| --- | --- |
| Platform | Ubuntu 24.04 · x86-64 · GPU |
| Toolchain | CUDA Toolkit 13.2.1 · `nvcc` · GCC/G++ · Make · pkg-config |
| Python | 3.12 · development headers · pip · venv |
| Utilities | Git, Git LFS, rsync, tmux, htop, nvtop |
| Host driver | NVIDIA R595 or newer on the host |

```bash
docker pull ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2
```

## Run on NoctNode

1. Choose a **GPU** plan and region. In **Preinstalled environment**, select **CUDA** and check the version against the tag above.
2. Review the hourly price and disk size before creating the instance. The first launch may take longer while the image downloads.
3. Once the instance is running, connect by [SSH or web terminal](https://docs.noctnode.com/en/guide/ssh) and run the example below.

### Compile a kernel on the GPU instance

`nvcc --version` checks the compiler. The next commands build for the GPU visible to the instance, run a single thread on it, and read the result back on the CPU.

```bash
nvcc --version
work=$(mktemp -d /home/work/cuda-demo.XXXXXX)
cat > "$work/multiply.cu" <<'CU'
#include <cuda_runtime.h>
#include <cstdio>

__global__ void multiply(int *out) { *out = 6 * 7; }

int main() {
    int *device = nullptr;
    int result = 0;
    cudaError_t err = cudaMalloc(&device, sizeof(int));
    if (err == cudaSuccess) {
        multiply<<<1, 1>>>(device);
        err = cudaMemcpy(&result, device, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(device);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        return 1;
    }
    std::printf("GPU result = %d\n", result);
    return result == 42 ? 0 : 1;
}
CU
nvcc -arch=native "$work/multiply.cu" -o "$work/multiply" && "$work/multiply"
```

A successful run prints `GPU result = 42`. The source and executable are in `$work`. Recompile on the target machine when moving to another GPU architecture.

> **Keep your work.** Save files under `/home/work` and copy anything you need off the instance before [destroying it](https://docs.noctnode.com/en/guide/instances). Closing your terminal leaves the instance running and billable.

## Run with Docker

For GPU access, the host needs a compatible NVIDIA driver and the NVIDIA Container Toolkit.

```bash
docker run --rm --platform linux/amd64 --entrypoint nvcc \
  ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2 --version
```

The compiler check works without GPU access. To run the kernel locally, start a GPU shell and paste the example above, replacing `/home/work` with `/tmp`.

```bash
docker run --rm -it --platform linux/amd64 --gpus all \
  ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2 bash
```

## Troubleshooting

**The compiler works but the kernel fails**

Check that the instance has a GPU. For Docker, check the NVIDIA driver on the host and confirm that you started the container with `--gpus all`.

**A build cannot find `torch`**

This image ships the CUDA toolchain. Use the [PyTorch image](https://github.com/Lumina55-AI/noctnode-pytorch) if the build needs PyTorch headers or `torch.utils.cpp_extension`.

## Build and publish

From the repository root, build the [Dockerfile](./Dockerfile) and check the local image.

```bash
docker build --platform linux/amd64 -t noctnode-cuda:local .
docker run --rm --entrypoint nvcc noctnode-cuda:local --version
```

To publish a release, add a new tag at the start of `versions` in [template.json](./template.json). Update the Dockerfile and both READMEs to match. Run [Publish image](./.github/workflows/publish.yml) from the [Actions tab](https://github.com/Lumina55-AI/noctnode-cuda/actions/workflows/publish.yml) on `main`. The workflow needs **Write** access to the matching GHCR package. Published tags stay immutable.
