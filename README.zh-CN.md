<p align="center">
  <img src="./icon.svg" alt="NVIDIA" width="64" height="64">
</p>

<h1 align="center">NoctNode CUDA</h1>

<p align="center">使用 CUDA 13.2.1 开发工具包编译并运行 CUDA C++。</p>

<p align="center">
  <a href="https://console.noctnode.com/instances/new?kind=gpu">创建实例</a> ·
  <a href="https://github.com/Lumina55-AI/noctnode-cuda/pkgs/container/noctnode-cuda">镜像包</a> ·
  <a href="https://docs.noctnode.com/guide/environments">配置指南</a> ·
  <a href="./README.md">English</a>
</p>

适合编写 GPU 内核、构建原生扩展，或自行指定 GPU 库的版本。希望开机就能 `import torch` 的用户可以直接选择 [NoctNode PyTorch](https://github.com/Lumina55-AI/noctnode-pytorch)。

| 环境 | 当前版本 |
| --- | --- |
| 运行平台 | Ubuntu 24.04 · x86-64 · GPU |
| 编译工具 | CUDA Toolkit 13.2.1、`nvcc`、GCC/G++、Make、pkg-config |
| Python | 3.12、开发头文件、pip、venv |
| 常用工具 | Git、Git LFS、rsync、tmux、htop、nvtop |
| 平台驱动要求 | 宿主机 NVIDIA 驱动分支 R595 或更高 |

```bash
docker pull ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2
```

## 在 NoctNode 上运行

1. 选择 **GPU** 套餐和区域，在 **预装环境与应用** 中选择 **CUDA**，核对上方的镜像版本。
2. 确认小时价和磁盘容量后创建实例。首次启动可能需要等待镜像下载。
3. 实例进入运行状态后，通过 [SSH 或网页终端](https://docs.noctnode.com/guide/ssh) 登录，执行下面的示例。

### 在 GPU 实例中编译一个内核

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

成功时输出 `GPU result = 42`。源文件和可执行文件都在 `$work` 目录。换到其他架构的 GPU 时，在目标机器上重新编译。

> **保存成果**　将文件放在 `/home/work`，并在[销毁实例](https://docs.noctnode.com/guide/instances)前把需要保留的内容备份到实例外。关闭终端后，运行中的实例仍会计费。

## 在本地使用 Docker

在本机使用 GPU 时，宿主机还需要兼容的 NVIDIA 驱动和 NVIDIA Container Toolkit。

```bash
docker run --rm --platform linux/amd64 --entrypoint nvcc \
  ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2 --version
```

只检查编译器版本无需 GPU。要在本机运行内核，先进入下面的 GPU 容器，再粘贴上面的示例，将 `/home/work` 换成 `/tmp`。

```bash
docker run --rm -it --platform linux/amd64 --gpus all \
  ghcr.io/lumina55-ai/noctnode-cuda:13.2.1-py312-ubuntu24.04-r2 bash
```

## 常见问题

**能看到编译器版本，运行内核却失败**

确认当前实例分配了 GPU。在本地使用 Docker 时，检查宿主机的 NVIDIA 驱动，并确认启动容器时带了 `--gpus all`。

**编译扩展时找不到 `torch`**

这个镜像提供 CUDA 工具链。若构建过程还需要 PyTorch 头文件或 `torch.utils.cpp_extension`，可以直接使用 [PyTorch 镜像](https://github.com/Lumina55-AI/noctnode-pytorch)。

## 构建与发布

在仓库根目录使用 [Dockerfile](./Dockerfile) 构建镜像，然后检查本地版本。

```bash
docker build --platform linux/amd64 -t noctnode-cuda:local .
docker run --rm --entrypoint nvcc noctnode-cuda:local --version
```

发布新版本时，在 [template.json](./template.json) 的 `versions` 数组首位添加新标签，同步更新 Dockerfile 和中英文说明。在 [Actions](https://github.com/Lumina55-AI/noctnode-cuda/actions/workflows/publish.yml) 中选择 `main` 分支运行 [Publish image](./.github/workflows/publish.yml)。工作流需要对应 GHCR 包的 **Write** 权限。已发布的标签不可覆盖。
