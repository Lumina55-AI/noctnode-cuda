<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">使用完整 CUDA Toolkit 和 Python 3.12 编译 GPU 内核与 C++ 原生扩展。</p>

| 镜像版本 | CUDA Toolkit（含 `nvcc`） | 最低驱动 | 基础系统 |
| --- | --- | --- | --- |
| `13.2.1-py312-ubuntu24.04-r3` | 完整 CUDA Toolkit 13.2.1（含 `nvcc`） | NVIDIA R595+ | Ubuntu 24.04 · x86-64 · GPU（推荐） |
| `12.8.2-py312-ubuntu24.04-r1` | 完整 CUDA Toolkit 12.8.2（含 `nvcc`） | NVIDIA R570+ | Ubuntu 24.04 · x86-64 · GPU |

两个版本均包含位于 `/usr/local/cuda/bin` 的**完整 CUDA Toolkit 与 `nvcc`**，以及 GCC/G++、Make、`pkg-config`、Python 3.12（含开发头文件、`pip`、`venv`）、Git、Git LFS、`curl`、`wget`、`rsync`、Vim、nano、`tmux`、`less`、`jq`、`htop`、`nvtop`、`file`、`zip`、`unzip`、`procps`、`iproute2` 和 DNS 工具（`dig`）。未预装 PyTorch 等深度学习框架。

创建实例时选择 **GPU** 套餐，在「预装环境与应用」中选择 **CUDA**，按上表选择对应版本。实例运行后，打开网页终端或通过 SSH 登录。

## 在 GPU 实例中编译并运行内核

先显式将 `/usr/local/cuda/bin` 加入 `PATH`，确保在精简 SSH 环境下也能找到 `nvcc`。下面的示例会针对当前可见的 GPU 编译程序、在 GPU 上运行计算并读回结果。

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

成功时输出 `GPU result = 42`，源文件与可执行文件均保存在 `$work` 目录。

## 常见问题

**提示找不到 `nvcc`？** 先执行 `export PATH="/usr/local/cuda/bin:$PATH"`，或直接调用 `/usr/local/cuda/bin/nvcc`。

**能查看编译器版本，但运行内核失败？** 运行 `nvidia-smi` 检查实例能否识别 GPU。若可执行文件来自其他显卡型号，请在当前实例用 `nvcc -arch=native` 重新编译。

**`pip` 提示 `externally-managed-environment`？** 在 `/home/work` 下的项目目录中创建虚拟环境（`python -m venv .venv && source .venv/bin/activate`），再执行 `python -m pip install`。需要 `torch.utils.cpp_extension` 时请选用 PyTorch 模板。

> 请将文件保存在 `/home/work`，销毁实例前先备份到实例外。关闭终端后，运行中的实例仍会计费。
