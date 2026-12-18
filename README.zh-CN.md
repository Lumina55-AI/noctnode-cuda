<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">使用 CUDA Toolkit 13.2.1 编译 GPU 内核和 C++ 扩展。</p>

| 环境 | 说明 |
| --- | --- |
| 镜像版本 | `13.2.1-py312-ubuntu24.04-r2` |
| 运行平台 | Ubuntu 24.04 · x86-64 · GPU |
| 编译工具 | CUDA Toolkit 13.2.1、`nvcc`、GCC/G++、Make、pkg-config |
| Python | 3.12、开发头文件、pip、venv |
| 常用工具 | Git、Git LFS、rsync、tmux、htop、nvtop |

创建实例时选择 **GPU** 套餐，在「预装环境与应用」中选择 **CUDA**，核对上表中的版本。实例运行后，打开网页终端或通过 SSH 登录。

## 在 GPU 实例中编译一个内核

`nvcc --version` 用来检查编译器。下面的示例会针对当前可见的 GPU 编译程序，在 GPU 上启动一个线程计算乘法，再把结果读回 CPU。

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

成功时输出 `GPU result = 42`。源文件和可执行文件都在 `$work` 目录。

## 常见问题

**能查看编译器版本，为什么运行内核时会失败？**

运行 `nvidia-smi` 检查实例能否识别 GPU。如果可执行文件来自另一种 GPU，请在当前实例中用 `nvcc -arch=native` 重新编译源码。

**编译扩展时找不到 `torch`**

这个模板没有预装 PyTorch。需要 `torch.utils.cpp_extension` 时，可使用 PyTorch 模板。

> 请将文件保存在 `/home/work`，销毁实例前先备份到实例外。关闭终端后，运行中的实例仍会计费。
