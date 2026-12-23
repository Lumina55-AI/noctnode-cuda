<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">Compile CUDA C++ kernels and native GPU extensions with the full CUDA Toolkit and Python 3.12.</p>

| Version | CUDA Toolkit (`nvcc`) | Min NVIDIA Driver | Base OS |
| --- | --- | --- | --- |
| `13.2.1-py312-ubuntu24.04-r3` | Full CUDA Toolkit 13.2.1 (`nvcc`) | R595+ | Ubuntu 24.04 · x86-64 · GPU (recommended) |
| `12.8.2-py312-ubuntu24.04-r1` | Full CUDA Toolkit 12.8.2 (`nvcc`) | R570+ | Ubuntu 24.04 · x86-64 · GPU |

Both versions include the **full CUDA Toolkit and `nvcc`** under `/usr/local/cuda/bin`, GCC/G++, Make, `pkg-config`, Python 3.12 with headers, `pip`, `venv`, Git, Git LFS, `curl`, `wget`, `rsync`, Vim, nano, `tmux`, `less`, `jq`, `htop`, `nvtop`, `file`, `zip`, `unzip`, `procps`, `iproute2`, and DNS utilities (`dig`). Deep learning frameworks such as PyTorch are not preinstalled.

Choose a **GPU** plan. Under **Preinstalled environment**, select **CUDA** and pick the version that matches your toolkit and driver needs. Once the instance is running, open the web terminal or connect over SSH.

## Compile and run a CUDA kernel

Add `/usr/local/cuda/bin` to `PATH` explicitly so `nvcc` works in any SSH shell. The example compiles for the visible GPU, runs one thread on it, and verifies the result on the CPU.

```bash
export PATH="/usr/local/cuda/bin:$PATH"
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

Expect `GPU result = 42`. The source file and compiled binary are saved under `$work`.

## Troubleshooting

**`nvcc: command not found`?** Run `export PATH="/usr/local/cuda/bin:$PATH"` or call `/usr/local/cuda/bin/nvcc` directly.

**The compiler works but the kernel fails?** Run `nvidia-smi` to confirm the instance sees a GPU. Recompile with `nvcc -arch=native` if moving binaries across GPU generations.

**`pip` reports `externally-managed-environment`?** Create a virtual environment in your project folder under `/home/work` (`python -m venv .venv && source .venv/bin/activate`) before running `python -m pip install`. If your extension needs `torch.utils.cpp_extension`, choose the PyTorch template.

> Save your work in `/home/work` and back it up outside the instance before destroying it. Closing the terminal leaves the instance running and billable.
