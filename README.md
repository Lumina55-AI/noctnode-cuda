<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">Compile CUDA C++ kernels and native extensions with CUDA Toolkit 13.2.1.</p>

| Environment | Details |
| --- | --- |
| Version | `13.2.1-py312-ubuntu24.04-r2` |
| Platform | Ubuntu 24.04 · x86-64 · GPU |
| Toolchain | CUDA Toolkit 13.2.1 · `nvcc` · GCC/G++ · Make · pkg-config |
| Python | 3.12 · development headers · pip · venv |
| Utilities | Git, Git LFS, rsync, tmux, htop, nvtop |

Choose a **GPU** plan. Under **Preinstalled environment**, select **CUDA** and check the version shown above. Once the instance is running, open the web terminal or connect over SSH.

## Compile a kernel on the GPU instance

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

A successful run prints `GPU result = 42`. The source and executable are in `$work`.

## Troubleshooting

**The compiler works but the kernel fails**

Run `nvidia-smi` to check whether the instance can see a GPU. If you moved the executable from another GPU, recompile the source on this instance with `nvcc -arch=native`.

**An extension cannot find `torch`**

PyTorch is not preinstalled. Choose the PyTorch template if your extension needs `torch.utils.cpp_extension`.

> Save your work in `/home/work` and back it up outside the instance before destroying it. Closing the terminal leaves the instance running and billable.
