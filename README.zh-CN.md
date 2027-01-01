# 1CatRT · 为混合立方体 NVLink 优化

**本仓库 Fork 自 [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT)** · [English](README.md) · [上游 Issue #2317](https://github.com/1CatAI/1CatRT/issues/2317) · [许可证](LICENSE) · [第三方声明](NOTICE)

## Agnes 3.1 Flash 42B · NVFP4 · V100 SXM2

[量化工具与逐条实测](https://github.com/yayamiao-lab/V100-Inference-Lab/tree/main/agnes) · [固定版本补丁与构建说明](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink/blob/a068f705822265e3ccc78f41a0a5424043c0c25d/experiments/agnes/README.md) · [Issue #2514](https://github.com/1CatAI/1CatRT/issues/2514)

双卡选一对 NV2，四卡按双链路配对排列。每卡 32 GB、150 W、700 MHz 上限，单请求、MTP3、INT8 KV。解码取 32K 容量下 12 条关闭思考和前缀复用的贪心请求。首正文来自另一组 12 题采样，包含思考时间。

| TP | 短请求解码 (tok/s) | xhigh 首正文中位数 (s) |
|---|---:|---:|
| TP2 | 144.24 | 39.315 |
| TP4 | 204.62 | 28.445 |

Agnes 的第 16–19 层连续出现三次。重复部分 192/192 个张量完全一致，仍执行 48 层，各层状态独立。只在核验后共享路由专家存储，共省约 3.375 GiB。

### 从默认分支运行 Agnes

默认构建保留 Qwen4。Agnes 改动了模型布局，请先按上面的量化说明生成 NVFP4，再从本 fork 根目录执行以下命令，将实验分支的补丁应用到独立工作树。使用 Linux、CUDA 12.9 和 GCC 13，单独保存构建和缓存。

```bash
git fetch --no-tags origin refs/heads/experiments/agnes-3.1
patchfile="$PWD/../agnes-cat.patch"
git show a068f705822265e3ccc78f41a0a5424043c0c25d:experiments/agnes/agnes.patch > "$patchfile"
git fetch --no-tags https://github.com/1CatAI/1CatRT.git b4283781a6c11da6f795e63c734fe75741a33426
git worktree add --detach "../agnes-cat" b4283781a6c11da6f795e63c734fe75741a33426
cd "../agnes-cat"
git apply --check "$patchfile"
git apply "$patchfile"
```

按固定版本说明构建 SM70 后端和 onecat CLI，将 ONECAT_BACKEND_LIB 指向对应的动态库。NV 指向混合 NVFP4 目录，PACK2 指向新建的 TP2 包目录。将配置、分词器资源、tokenizer-compat 目录和模板复制到独立的 FRONT 目录，排除权重分片、索引、临时文件及转换记录。

```bash
onecat pack --model "$NV" --tp 2 --out "$PACK2"
ONECAT_AGNES_SHARE=1 ONECAT_BENCH_NO_PREFIX=1 onecat serve --model "$FRONT" --pack-dir "$PACK2" --tp 2 --devices 0,1 --served-name agnes --host 127.0.0.1 --port 8080 --kv-codec int8 --hicache-gb 0 --mtp-steps 3 --no-spec-dynamic --force-include-usage --gpu-memory-util 0.90 --max-context 1048576 --max-concurrency 1 --prefill-chunk 2048 --default-max-tokens 131072 --request-timeout-s 14400
```

TP4 需要重新用 `--tp 4` 打包，启动时换用新包、`--tp 4 --devices 0,1,2,3` 和 `--gpu-memory-util 0.65`。

向 `/v1/chat/completions` 发送文本请求，使用 `model=agnes`、`reasoning_effort=xhigh`、`thinking_budget=65536`、`max_tokens=131072`。上下文 1,048,576 包含输出，思考计入输出。保留全部输出时，渲染后输入最多 917,504 token。长生成有重复风险。以上命令演示大容量配置，短请求数据只适用于上述 32K 测试。合并后的补丁通过固定版本应用检查，未对全新构建重新计时。

## Qwen4-35B-A3B · 原有调优记录

四张 V100 虽然两两直连，带宽却有差别。测试机上有两对互不重叠的 GPU 各由两条 NVLink 相连，另外四条边各有一条。我们先让 DCP2 在双链路上交换数据，再减少每次同步需要参与的 warp 数。

**默认分支 `main` 已包含 SM70 大块交换优化。** 从本仓库编译时默认每块 64 线程、分块 1 MiB。上游预编译包不含本修改。下表的四卡数据来自 v2.1.0 实验构建，当前移植版的验证范围见报告。

```bash
git clone --depth 1 https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink.git
cd 1CatRT-HybridCube-NVLink
```

[完整调优报告与复现命令](docs/mixed-nvlink.md) · [通信实现](csrc/core/comm/nvlink_comm_init.cu) · [四卡回归测试](csrc/sm70/tests/test_dcp_pair.cu)

先固定双链路配对，再单独改变线程数，最后评估分块与显存的取舍。先验收交换字节、保护区和同步计数，再看整机等待时间。两端须使用同一构建、相同消息顺序和匹配的通信网格。

### 如何启用与回退

- **调整卡序。** TP4 配两个 KV 头时，逻辑卡 0 和 1、2 和 3 分别交换数据。先运行 `nvidia-smi topo -m` 找出两对 NV2，再分配逻辑卡号。物理编号因机器而异。
- **默认值 `1`。** 对 TP4、NVLink、逻辑编号异或 1 的卡对，消息至少 8 MiB 且为 16 字节的倍数时，每块由 256 改为 64 线程。保留原有网格上限、1 MiB 分块和短消息路径。
- **选项 `4` 或 `0`。** 配置 CMake 时加 `-DONECAT_SM70_DCP_BULK_MIB=4`，用每个通信组每卡额外 8 MiB 换取较少同步。设为 `0` 恢复原调度。切换后重新编译并加载对应动态库。

### 四卡整机实测

Qwen4-35B-A3B NVFP4，TP4、FP16 KV、动态 MTP5，预填充每块 8,192 token，频率上限 1,250 MHz、每卡 150 W。下表始终使用两对双链路。每种构建跑两轮，合计相同的 10 个请求、1,021,986 个输入 token。

| 每块线程数 | 传输分块 | 预填充 token/s | 解码 token/s | 请求总耗时 |
|---:|---:|---:|---:|---:|
| 256 | 1 MiB | 14,388 | 495.7 | 75.551 秒 |
| 128 | 1 MiB | 14,737 | 494.7 | 73.867 秒 |
| 64 | 1 MiB | 14,842 | 491.4 | 73.406 秒 |
| 64 | 4 MiB | **14,908** | 495.1 | **73.098 秒** |

两项修改合用时，**预填充提高 3.61%**，解码速度接近基线。10 个请求的输出指纹逐一相同，其中 8 个触及 129 token 上限，长回答质量仍需单独验证。

另一组 64 个请求只调整卡序，预填充从 14,488 升至 14,613 token/s（+0.86%）。两组实验负载不同，增幅不能相加。[单、双链路交换计时](https://github.com/1CatAI/1CatRT/issues/2317)

---

**上游技术文档** · 除标明本 fork 的 SM70 源码构建步骤外，以下安装说明和基准数据对应上游构建。

1CatRT（原 1Cat-vLLM）是面向本地部署的原生推理引擎，目前重点优化 **NVIDIA Volta（SM70）** 和 **Ampere（SM86）**。从单卡对话、四卡并发编程到多节点 DeepSeek 柜机，应用都能通过同一套 API 接入。

**[v2.1.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0)** 新增 Mistral 5 Nano 95B、Muse-Glimmer 1.5 30B 和 RTX 3090 原生后端。V100 还可用 MiniMax H3 生成图像和带立体声的视频。推理使用 Rust 2024 和预编译 CUDA 内核，无需 Python、PyTorch、vLLM 或 Triton JIT。

- **Tesla V100 · SM70**　[安装或升级](#sm70-安装) · [千问四卡机](#千问四卡机) · [单卡与双卡](#单卡与双卡对照) · [DeepSeek 柜机](#deepseek-柜机)
- **RTX 3090 · SM86**　[源码构建](#sm86-源码构建) · [双卡 256K 实测](#rtx-3090-双卡) · [专项报告](https://1catai.com/results/SM86/)

[实测概览](#实测概览) · [四卡新模型](#四卡新模型) · [MiniMax H3](#minimax-h3) · [引擎架构](#引擎架构)

## 实测概览

| 硬件 | 工作负载 | 代表性实测 |
| --- | --- | --- |
| [4 × V100 32 GB](#千问四卡机) | Qwen4-35B-A3B NVFP4 · DFlash2 | 8K 输入，16 路合计 **4,442 tok/s** |
| [4 × V100 32 GB](#四卡新模型) | Mistral 5 Nano 95B · 内置 MTP | 24 路代码生成合计 **2,059 tok/s** |
| [4 × V100 16 GB](#千问四卡机) | Qwen4 NVFP4 · DFlash2 环形缓存 | [早期 V2 实测](https://github.com/1CatAI/1CatRT/pull/1900)可容纳 **两路 512K** |
| [12 × V100 32 GB](#deepseek-柜机) | DeepSeek-V4.1-Flash · 三节点 | 1K 输入，8 路合计 **393.8 tok/s** |
| [16 × V100 32 GB](#deepseek-柜机) | DeepSeek-V4.1-Flash · 四节点 | 512K 窗口，32 路合计 **1,347.9 tok/s** |
| [2 × RTX 3090 48 GiB](#rtx-3090-双卡) | Qwen4 FP8 · NVLink | 256K 输入，单路基础解码 **159.3 tok/s**，DFlash2 **471.4 tok/s** |

[2.1.0 交互报告](https://1catai.com/results/2.1.0/) · [SM86 专项报告](https://1catai.com/results/SM86/) · [质量验收](#质量验收)

并发吞吐是所有请求的输出总和。KV 容量表示缓存池能容纳的 token 总数，单个请求仍受模型窗口限制。

## 快速开始

安装 **v2.1.0** 时，V100 使用 [SM70 发行包](#sm70-安装)，RTX 3090 使用 [SM86 源码构建](#sm86-源码构建)。

### SM70 安装

以下命令独立安装 **1CatRT v2.1.0（仅限 SM70）**。**Ubuntu 22.04 / 24.04（x86_64）** 需要兼容 CUDA 12 的 NVIDIA 驱动。默认包自带 CUDA 运行库，安装脚本会校验压缩包的 SHA-256。

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.1.0
onecat --version
onecat doctor
```

**从 2.0.x 升级**　C ABI 已升至 [`20400`](csrc/core/include/onecat/types.h#L16)。用同一发行包成对更新 `onecat` 和 `lib1cat_sm70.so`，再运行 `onecat doctor` 确认加载的库。模型权重需单独准备。

[Ubuntu 安装包 .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt_2.1.0_amd64.deb) · [便携包 .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt-2.1.0-linux-x86_64-sm70.tar.gz) · [校验值](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/SHA256SUMS) · [柜机多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155)

[V100 启动命令生成器与 2.1.0 实拍报告](https://1catai.com/results/2.1.0/#sec-cmd) · [下载 v2.1.0 离线报告](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/report-2.1.0.html)

<details>
<summary><strong>在四张 V100 上启动千问 4，发送第一条消息</strong></summary>

### 启动千问

`--model` 需传入**本地权重路径**（Hugging Face Safetensors 目录、GGUF 文件或已打包 `.1cw` 目录），引擎不会自动从线上拉取仓库名。先下载 [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 完整权重，再修改下方路径。首次打包会在 `~/.cache/1cat/packs` 生成 `.1cw` 缓存，请预留 **源权重大小 + 2 GiB** 的磁盘空间。

**4 × 16 GB · 使用模型自带的 MTP，无需额外的草稿权重**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB 或 4 × 16 GB · 使用 DFlash2**，另行准备 [DFlash2 草稿权重](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)。两种启动方式任选其一。

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --kv-codec int8 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### 发送第一条消息

在同一台机器上打开另一个终端。就绪接口返回 `"ready": true` 后，即可通过 OpenAI 兼容接口对话。

```bash
curl -fsS http://127.0.0.1:18000/ready &&
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "用一句话解释张量并行。"}],
    "max_tokens": 256
  }'
```

</details>

<details>
<summary><strong>免 root 安装、精简包、Docker 与源码构建</strong></summary>

安装到用户目录时，将上面的 `sudo bash -s -- --version 2.1.0` 换成 `bash -s -- --version 2.1.0 --user`，并将 `~/.local/bin` 加入 `PATH`。已安装 CUDA 12 运行库的主机可追加 `--thin` 使用精简包。下载 Ubuntu 安装包后可执行 `sudo apt install ./1catrt_2.1.0_amd64.deb`。

**Docker** · 在 v2.1.0 源码根目录执行。

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.1.0 .
docker run --gpus all --ipc=host -p 127.0.0.1:18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.1.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4 --kv-codec int8
```

**从本 fork 构建 SM70 优化版** · 需要 CUDA Toolkit 12.8、CMake 3.20+、Ninja、GCC C++20 和 Rust 1.95.0。

```bash
git clone --depth 1 https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink.git
cd 1CatRT-HybridCube-NVLink

cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 8

export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
export PATH="$PWD/crates/target/release:$PATH"
onecat doctor
```

</details>

网关支持 Chat Completions、Responses 和 Messages 三种协议，均可流式返回工具参数。OpenAI 兼容地址为 `http://127.0.0.1:18000/v1`，监控端点为 `/metrics`。另支持 MCP 和动态 LoRA。

### SM86 源码构建

v2.1.0 的预编译包只含 SM70 后端。RTX 3090 用户请在 Linux x86_64 上准备 CUDA Toolkit 12.8、CMake 3.20+、Ninja、支持 C++20 的 GCC 和 Rust 1.95.0。

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/1CatAI/1CatRT.git
cd 1CatRT
cmake -S csrc/sm86 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm86 --target 1cat_sm86 -j 8
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
./crates/target/release/onecat doctor
```

确认 `doctor` 显示 `lib1cat_sm86.so`。启动服务时使用本次构建的 `./crates/target/release/onecat`，并保留 `ONECAT_SM86_LIB_DIR`。要复现[专项报告](https://1catai.com/results/SM86/)，请将源码切换至 [`ba4f7f6`](https://github.com/1CatAI/1CatRT/tree/ba4f7f6994e140d1fd1ac059b59037c57e85b9b9) 并重新构建两者。

## 开发进展

[v2.1.0 发布说明](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · [157 个提交与 139 个合并 PR](https://1catai.com/results/2.1.0/#sec-prs) · [更新日志](CHANGELOG.md)

- **新模型**　[四卡 V100](#四卡新模型) 支持 Mistral 5 Nano 和 Muse-Glimmer 1.5。MiniMax H3 增加原生图像与音视频生成。
- **多轮会话**　[分层 Host KV](#host-kv) 用主机内存扩展缓存。调度器在生成期间滚动保存前缀状态，后续请求可以从更近的检查点继续。
- **工具调用**　三种协议共用增量解析器。参数边生成边发送，解析开销随输出长度线性增长。响应被强制截断时，网关会报告中断。
- **稳定性**　修复 mHC 同步、575.x 驱动内存拷贝和 cuBLAS 首次加载时的死锁。详见[版本记录](RELEASE.md)。

## MiniMax H3

在 V100 上，`onecat image` 可生成图片，`onecat video` 可根据文字、参考图或视频生成 3–15 秒的有声视频。支持 TP2 和 TP4，无需 PyTorch 或 ComfyUI。

**Ref2VA 生成耗时** · 8 步 Turbo LoRA，含 32 kHz 立体声。生成 3 秒 480p 短片，四张 V100 用时 **18.25 秒**，与报告中的 RTX 3090 48 GB 相比提速 **2.05×**。

| 成片规格 | RTX 3090 48 GB | 2 × V100 32 GB | 4 × V100 32 GB |
| --- | ---: | ---: | ---: |
| 3 秒 · 864 × 480 | 37.4 秒 | 30.80 秒 | **18.25 秒** |
| 5 秒 · 1344 × 768 | 233.1 秒 | 207.14 秒 | **133.27 秒** |
| 8 秒 · 960 × 544 | 161.3 秒 | — | **97.04 秒** |

**H3 Image** · 四卡 32 GB 使用 6 步 INT8 生成一张 1344 × 768 图片，耗时 1.32 秒。四卡 16 GB 可使用 [`--low-vram`](docs/h3-image.md) 保留量化权重。[权重和启动命令](https://1catai.com/results/2.1.0/#sec-h3)

## 引擎架构

**一套服务接口，两套 CUDA 后端。** `onecat` 按设备架构[加载匹配的动态库](crates/onecat-sys/src/loader.rs)。切换 GPU 时，应用沿用原有请求格式，模型和调度器复用相同的 Rust 实现。

[![1CatRT 2.1.0 架构。Rust 调度模型与分层缓存，通过统一 C ABI 调用 V100 或 RTX 3090 后端。](docs/assets/1catrt-architecture-v2.1.zh-CN.svg)](docs/assets/1catrt-architecture-v2.1.zh-CN.svg)

- **[共享层](csrc/core)** 定义 C ABI，管理显存、CUDA Graph 与多卡通信。Rust 在加载权重前核对库版本，避免混用不兼容的算子。
- **[V100 · SM70](csrc/sm70)** 用 Volta Tensor Core 加速分块预填充，融合专家权重解码与矩阵乘法，减少 NVFP4 和 MXFP4 权重的重复读取。
- **[RTX 3090 · SM86](csrc/sm86)** 用 FlashAttention-2 预填充，解码时让多个线程块并行读取 QSA 选中的 KV 页。Qwen4 FP8 在 [256K 测试](https://github.com/1CatAI/1CatRT/pull/2088)中的基础解码从 **11.98 降至 6.28 毫秒/token**。

[发布审计](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0)覆盖 **2,668 个 SM70** 和 **1,173 个 SM86** 预编译内核，`max_lmem = 0 B`。

### Host KV

[分层缓存](docs/design/unified-tiered-host-kv.md)把频繁访问的 KV 块留在显存。默认按需分配主机内存，保存可复用的前缀状态。对支持稀疏注意力的模型，指定 `--hicache-gb` 后，主机内存还可存放正在生成的请求所需的 KV 块。

**四卡 Flash-Next 示例** · 4 × V100 32 GB，MTP5，分片 FP16 索引。仅用显存时可缓存 **93.8 万**个 token，分配 32 GiB 主机内存预算后总容量达 **206 万**，其中约 38 万留在显存。

```bash
onecat serve --model /models/Qwen3.8-Flash-Next-NVFP4 \
  --tp 4 --kv-codec int8 --mtp-steps 5 --qsa-index sharded-fp16 \
  --hicache-gb 32 --host 127.0.0.1 --port 18000
```

[另一组 24 路多轮测试](https://1catai.com/results/2.1.0/#sec-sm86-hostkv)中，启用两级前缀状态缓存后，第二轮命中率从 **6.36% 升至 99.17%**，整轮耗时从 **35.32 秒降至 5.35 秒**，Premix L2 配置进一步降至 **4.19 秒**。`--hicache-gb 0` 可关闭二级缓存。

### 多卡与多机

- **四卡机**把同一层的矩阵运算分到四张卡（TP4），在节点内汇总结果。千问的 DFlash2 草稿模型复用 2,048 个 token 的环形缓存，主模型保留完整上下文。
- **柜机**按层划分流水线阶段（PP），每个阶段在节点内使用 TP。各阶段同步缓存块的分配、命中与回收，续聊时可复用本地状态。
- **跨集群预填充与解码分离**（PD）让一组节点读长文，另一组节点持续生成。[PD 路由器](https://github.com/1CatAI/1CatRT/pull/1923)支持 1P1D 和多组预填充、解码节点（mPnD），通过 16 路 InfiniBand RDMA 只传缺失的缓存块。两侧前缀命中率均超过 95%。解码端省去重复的状态快照，每卡释放约 3 GiB 显存。

<details>
<summary><strong>展开源码索引与请求流程 · 10 个 Rust 模块和两个 CUDA 后端</strong></summary>

| 职责 | Rust 模块 | 关键工作 |
| --- | --- | --- |
| 入口与网关 | [`onecat-serve`](crates/onecat-serve) | 处理 Chat Completions、Responses 和 Messages 请求，渲染模板，传递 LoRA 标识和结构化输出约束。 |
| 入口与网关 | [`onecat-cli`](crates/onecat-cli) | 用同一个命令检查设备、规划显存、启动服务和压测。 |
| 调度与执行 | [`onecat-engine`](crates/onecat-engine) | 为生成中的请求预留 KV 空间，按预算分块处理长输入，组织连续批处理、采样和多机流水线。 |
| 模型与状态 | [`onecat-models`](crates/onecat-models) | 通过 ModelRunner 组织各家族的前向计算，按需复用图执行、MoE 路由与投机验证组件。 |
| 模型与状态 | [`onecat-kv`](crates/onecat-kv) | 按前缀查找可复用的 KV 块和混合模型状态。管理显存与主机内存中的缓存块。 |
| 模型与状态 | [`onecat-vision`](crates/onecat-vision) | 处理图像、视频帧与音频特征，为支持的模型生成视觉嵌入和位置编码。 |
| 规划与权重 | [`onecat-plan`](crates/onecat-plan) | 按模型、设备拓扑和可用显存估算权重、工作区、KV 缓存与并发预算。 |
| 规划与权重 | [`onecat-weights`](crates/onecat-weights) | 把适配的 Safetensors、GGUF 权重按执行配置打包。匹配已有缓存时跳过重打包。 |
| 算子接口 | [`onecat-ops`](crates/onecat-ops) | 用有类型的张量、设备缓冲区和流封装 GPU 操作，模型代码无需直接操作裸指针。 |
| 算子接口 | [`onecat-sys`](crates/onecat-sys) | 集中声明原生函数和结构体布局，提供 ABI 版本检查。 |

**模型实现** · [`mistral5`](crates/onecat-models/src/mistral5) 和 [`muse_glimmer`](crates/onecat-models/src/muse_glimmer) 与千问、DeepSeek 等家族复用[公共组件](crates/onecat-models/src/blocks)。调度器通过 `ModelRunner` 驱动模型。

**Rust 与 CUDA 的边界** · 只有 `onecat-ops` 直接依赖 `onecat-sys`。[C 头文件](csrc/core/include/onecat/types.h#L16)和 [Rust 绑定](crates/onecat-sys/src/ffi.rs#L9)共享 ABI `20400`，对应 414 个符号。

[共享运行时](csrc/core/runtime) · [多卡通信](csrc/core/comm) · [SM70 算子](csrc/sm70/kernels) · [SM86 算子](csrc/sm86/kernels) · [v2.0.0 架构图存档](docs/assets/1catrt-architecture.zh-CN.png)

### 一条请求如何生成回答

1. **接入** · 网关把消息套入模型模板，生成 token 序列，并按需准备多模态输入、语法约束和适配器标识。
2. **调度** · 查找最长可复用前缀，分配 KV 块并给正在生成的请求预留空间。未命中的长输入分块处理。
3. **编排** · 引擎将请求组成批次。四卡机在同一节点切分张量，柜机把微批次送往不同流水线阶段。
4. **执行** · 模型通过 Rust 封装和 C ABI 调用匹配的 GPU 算子。形状匹配时重放 CUDA Graph，减少 CPU 逐个提交算子的开销。
5. **验证与返回** · 启用投机解码时，目标模型验证候选 token。引擎提交已接受的结果、更新缓存，再由网关流式返回。

[调度策略](crates/onecat-engine/src/scheduler/policy.rs) · [分层 KV 实现](crates/onecat-models/src/blocks/tiered_kv.rs) · [1CPD 二进制协议](https://github.com/1CatAI/1CatRT/pull/1927)

</details>

## RTX 3090 双卡

[SM86 实测报告](https://1catai.com/results/SM86/)使用 **2 × RTX 3090 48 GiB**（Tensor Core 已解锁、NVLink NV4、TP2），对应 [`ba4f7f6`](https://github.com/1CatAI/1CatRT/pull/2088)。报告未覆盖 24 GB 显卡或仅通过 PCIe 互联的配置。

**256K 上下文** · 5 款模型、7 组配置，每次输入 262,000 个 token。预填充列统计输入速度，解码列统计关闭投机解码后的输出速度。

| 模型与权重 | 预填充<br>tok/s | 解码<br>tok/s |
| --- | ---: | ---: |
| **Qwen4-35B-A3B**<br>FP8 | **11,352** | **159.3** |
| Qwen3.5-35B-A3B<br>FP8 | 5,536 | 113.7 |
| Qwen3.8-27B<br>NVFP4 | 1,690 | 42.7 |
| Qwen3.8-27B<br>FP8 | 1,689 | 33.5 |
| Mistral 5 Nano 95B (NemoChonk)<br>MXFP4 | 7,324 | 120.5 |
| Muse-Glimmer-30B<br>NVFP4 | 2,200 | 56.5 |
| Muse-Glimmer-30B<br>BF16 | 2,288 | 25.6 |

**同机对照** · Qwen4 FP8 冷启动耗时 **2.59 秒**，vLLM 0.35 为 71.03 秒。256K 基础解码分别为 **159.3** 和 **132.2 tok/s**（+20.5%）。

**投机解码** · Qwen4 FP8 启用 DFlash2-7 后，输入 256 个 token 时生成速度为 **792.0 tok/s**，输入增至 256K 时为 **471.4 tok/s**。Qwen3.5 FP8 在 256K 下使用 MTP-4 达到 **158.9 tok/s**。

## 千问四卡机

### 4 × V100 32 GB · TP4

**Qwen4-35B-A3B NVFP4 + DFlash2** 在 8K 输入下，单路解码 **6.16 毫秒/轮**，16 路合计 **4,442 tok/s**。上下文增至 512K 时，单路为 **6.95 毫秒/轮**。纯显存 KV 容量从 [v2.0.0 的 387 万](https://1catai.com/results/2.0.0/#sec-v2v1) 增至 **547 万**个 token（+41%）。

| 模型与输入长度 | 冷预填充<br>输入 tok/s | 单路解码<br>毫秒/轮 |
| --- | ---: | ---: |
| **Qwen4 NVFP4 · DF7**<br>8K → 512K | **20,500 → 15,800** | **6.16 → 6.95** |
| Qwen4 FP8 · DF7<br>8K → 512K | 20,700 → 15,200 | 6.80 → 7.45 |
| Qwen3.8-27B QUASAR NVFP4 · MTP4<br>8K → 128K | 5,740 → 3,630 | 9.67 → 12.01 |
| Flash-Next NVFP4 · DF7<br>32K → 256K | 11,300 → 10,450 | 11.68 → 11.86 |

[2.1.0 四卡实测](https://1catai.com/results/2.1.0/#sec-data)使用 V100-SXM2 32 GB，频率 1,530 MHz。预填充速度按报告汇总表取近似值。DF7 使用外部 DFlash2 草稿，起草宽度为 7。MTP4 使用模型内置预测器。投机解码每轮可接受多个 token，不能将轮耗时直接换算为 tok/s。

**不加载外部草稿**时，Qwen4 NVFP4 使用 MTP4，8K 单路解码为 **6.63 毫秒/轮**，16 路合计 **2,935 tok/s**。

### 4 × V100 16 GB · TP4

[v2.1.0 启动命令生成器](https://1catai.com/results/2.1.0/#sec-cmd)推荐 Qwen4 NVFP4 搭配 DFlash2 和 INT8 KV。在[早期 V2 的 DFlash2 环形缓存实测](https://github.com/1CatAI/1CatRT/pull/1900)中，每卡草稿 KV 从 **1,156.6 MiB 降至 96.9 MiB**，节省 91.6%。总容量从 918,768 增至 1,261,376 个 token，可同时容纳 **两路 512K 上下文**。

<details>
<summary><strong>展开早期 V2 社区实测 · 四卡 16 GB 与四卡 32 GB</strong></summary>

### 4 × 32 GB · 代码生成与多人并发

| 任务 | 1 路 | 4 路合计 | 8 路合计 |
| --- | ---: | ---: | ---: |
| 代码生成 | **739** | **1,426** | **1,869** |
| 文件改写 | 882 | 1,694 | 2,300 |
| 正文写作 | 378 | 908 | 1,318 |
| 长文输入后续写 | 355 | 861 | 1,238 |

单位为输出 tok/s，多路为合计吞吐。[社区测试 #1911](https://github.com/1CatAI/1CatRT/pull/1911)使用开发版 `9c1e46a`、Qwen4-35B-A3B NVFP4、NVLink、DFlash2 和 FP16 KV。贪心解码只统计各路同时生成的阶段，不含排队与预填充。

### 4 × 16 GB · 长文档与双路对话

采用原生 MTP-4 和 INT8 KV 缓存，无需单独下载草稿模型。

| 使用场景 | V2 客户端实测 |
| --- | --- |
| 短上下文写作，生成 2,048 个 token | **286–315 tok/s** |
| 两路各生成 2,048 个 token，重叠 3.55 秒 | **每路约 280–300 tok/s** |
| 首次读取 32K / 120K 输入，无前缀命中 | 首个 token 分别用时 **2.2 / 8.4 秒** |

[社区测试 #1903](https://github.com/1CatAI/1CatRT/issues/1903) 与同帖双路补测使用四张通过 NVLink 全互联的 V100-SXM2。两组四卡测试的解码方式和任务不同，结果不能直接横比。

</details>

## 四卡新模型

[下载权重与草稿](https://1catai.com/results/2.1.0/#sec-new-models) · [生成启动命令](https://1catai.com/results/2.1.0/#sec-cmd)

| 4 × V100 32 GB · TP4 | 显存 KV 容量 | 8K 冷预填充 | 8K 并发总输出 |
| --- | ---: | ---: | ---: |
| **Mistral 5 Nano 95B** MXFP4 · MTP3 | 492 万 · FP8 | 12,500 tok/s | 24 路<br>**2,332 tok/s** |
| **Muse-Glimmer 1.5 30B** NVFP4 · DF7 | 386 万 · INT8 | 5,580 tok/s | 16 路<br>**2,031 tok/s** |
| Muse-Glimmer 1.5 30B BF16 · DF7 | 99 万 · INT8 | 5,250 tok/s | 8 路<br>**773 tok/s** |

- **Mistral 5 Nano** 的权重名为 `NemoChonk-Nano-95B-A7B-Preview`，内置 Pixtral 视觉和 MTP3，无需外部草稿。256K 冷预填充达 **10,100 tok/s**，单路解码 **8.34 毫秒/轮**。
- **Muse-Glimmer** 使用官方 D-Flash 草稿。NVFP4 搭配 FP16 环形缓存时可配置 1M 窗口，512K 单路输出 **276 tok/s**。改用两张 32 GB 卡和 INT8 KV，8 路合计 **786 tok/s**。

### 24 路编程助手

[社区实测 #2177](https://github.com/1CatAI/1CatRT/issues/2177)分别测试了 24 路代码生成和 24 个多轮 Agent。下表列出代码生成的总吞吐，以及 Agent 续聊时的首个 token 等待时间中位数和答对题数。

| 模型 | 总输出<br>tok/s | 首字 P50<br>毫秒 | 答对题数 |
| --- | ---: | ---: | ---: |
| Qwen4 NVFP4 | **3,661** | 218 | 284/284 |
| Flash-Next | 2,244 | 408 | 178/179 |
| Mistral 5 Nano | 2,059 | **195** | 96/96 |
| Muse-Glimmer | 1,708 | 459 | 79/79 |

## DeepSeek 柜机

**DeepSeek-V4.1-Flash · V100-SXM2 32 GB**。三节点可用 12 张卡部署。16 卡可按节点布局选择两段或四段流水线。

| 拓扑 | 测试负载 | 输出速度 |
| --- | --- | ---: |
| [12 卡 · PP3 × TP4](docs/pp3-3node-v100-deployment.md) | 1K 输入，8 路并发 | 合计 **393.8 tok/s** |
| [16 卡 · PP2 × TP8](https://github.com/1CatAI/1CatRT/pull/1984) | 46 个输入 token，单路贪心解码 | **328.5 tok/s** |
| [16 卡 · PP4 × TP4 × DCP4](https://github.com/1CatAI/1CatRT/pull/1875) | 512K 窗口，32 路并发 | 合计 **1,347.9 tok/s** |

[12 卡方案](https://github.com/1CatAI/1CatRT/pull/2143)比 16 卡少用四张卡，KV 池可容纳 **622 万**个 token。PP2 × TP8 使用两个八卡节点，PP4 × TP4 使用四个四卡节点。三行测试的输入和并发数不同。

### 18U 四节点实测

[18U 参考方案](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133)采用 4 台 Dell PowerEdge C4140，每台 4 张卡，节点间通过 56 Gb/s InfiniBand 互联。512K 配置下，INT8 MLA 缓存池可在多个请求间容纳 **1,706 万个 token**。

| 测试项目 | 条件 | 实测结果 |
| --- | --- | --- |
| [单路解码](https://github.com/1CatAI/1CatRT/pull/1875) | 128K 配置，固定 K=5 | **22.85 毫秒/轮** |
| [32 路并发](https://github.com/1CatAI/1CatRT/pull/1875) | 512K 配置，动态 DSpark-5 | 合计输出 **1,347.9 tok/s**，48.99 毫秒/轮 |
| [批量冷预填充](https://github.com/1CatAI/1CatRT/pull/1875) | 8 路 × 16K，均未命中缓存 | 合计输入 **13,194 tok/s** |
| [默认采样](https://github.com/1CatAI/1CatRT/pull/1921) | DSpark-5，`temperature=1.0`，`top_p=1.0` | 单路 **83.4 tok/s**，8 路合计 **558.5 tok/s** |
| [恢复长对话](https://github.com/1CatAI/1CatRT/pull/1915) | 插入 84 个请求后，原会话命中 148,720 / 148,743 个 token | 首个 token 等待时间从 **19.24 秒降至 0.44 秒**（43.7×） |

上表沿用 [v2.0.0 柜机测试](https://1catai.com/results/2.0.0/)，512K 指配置的上下文上限。各项测试的输入长度和采样方式不同。[另一次续聊测试](https://github.com/1CatAI/1CatRT/pull/1918)插入了 100 个请求，前缀命中率为 99.98%，首个 token 用时 0.569 秒。

**长文档进入时，已有对话还能继续生成。** 引擎分块处理新输入。在 [8 路生成期间插入 300K 冷预填充](https://github.com/1CatAI/1CatRT/pull/1915)的测试中，最长输出间隔从 60.5 秒降到 **4.05 秒**。可通过 `/v1/1cat/status` 和 `/metrics` 观察排队时间和生成间隔。

[多节点部署](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155)需要在各节点安装 `libnccl.so.2`，准备 Engram 文件和 DSpark-5 权重。跨集群 PD 分离也需要 NCCL。

## 单卡与双卡对照

每张 V100 为 32 GB。下表对比 Qwen4-35B-A3B NVFP4 和 Qwen3.8-27B 在 **8K 输入**下的表现。原始数据见[报告](https://1catai.com/results/2.1.0/#sec-data)中的「TP1/2/4 扩展 & 24-Agent 明细」。

| 指标 | 单卡 | 双卡 | 四卡 |
| --- | ---: | ---: | ---: |
| Qwen4 · KV 容量 | 14K | 1.63M | **5.47M** |
| Qwen4 · 预填充（tok/s） | 4,100 | 7,000 | **20,500** |
| Qwen4 · 单路（毫秒/轮） | 15.5 | 10.7 | **6.16** |
| Qwen3.8 · KV 容量 | 76K | 610K | **1.81M** |
| Qwen3.8 · 预填充（tok/s） | 1,600 | 2,900 | **5,740** |
| Qwen3.8 · 单路（tok/s） | 169 | 304 | **506** |

**单卡小模型** · Qwen2.5-7B 使用 AWQ、GPTQ4 和 GGUF，单路分别为 **413、409 和 193 tok/s**。Qwen2.5-VL-3B 单路 **444 tok/s**，8 路合计 **2,054 tok/s**。[v2.0.0 历史对照](https://1catai.com/results/2.0.0/#sec-512k)

<details>
<summary><strong>展开千问 4 单卡、双卡、四卡同条件对照 · 1Cat-vLLM v1.6.0 历史数据</strong></summary>

**历史基准 · 1Cat-vLLM v1.6.0**。同一款 Qwen4-35B-A3B-NVFP4、MTP-4 和 V100-SXM2 32 GB，比较不同卡数的表现。

| 卡数 | 单路生成 | 8K 真实文本预填充 | 单路生成相对单卡 |
| --- | ---: | ---: | ---: |
| 1 张 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 张 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4 张** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

[原始 TP1 / TP2 / TP4 测试](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230)使用1Cat-vLLM 的 Python 引擎。上表只比较同版本下的卡数差异。

</details>

## 质量验收

- [v2.1.0 发行验收](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · 1,325 项 Rust 单测通过。Ubuntu 22.04 容器验证两种 `.deb` 的安装与动态依赖，Ubuntu 24.04 四卡 V100 实机通过 `onecat doctor` 和 10 组 CUDA CTest。
- [分层缓存](https://1catai.com/results/2.1.0/#sec-sm86-hostkv) · L1 → L2 → L1 往返测试中，576/576 个结果逐位一致，最大对数概率差为 0。
- [SM86 长文检索](https://1catai.com/results/SM86/) · Qwen4 FP8 和 Muse-Glimmer NVFP4 分别从 249,956 和 209,210 个输入 token 中准确找回预埋数字。
- [v2.0.0 模型对齐](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B 的 NVFP4 与 FP8 两种格式各做 141 次对照，首选 token 均与官方 vLLM 一致。MultiPL-E 共 161 题，1CatRT 单路和 4 路均通过 **147 题**，对应的 vLLM 对照组通过 146 题和 147 题。
- [DeepSeek 工具调用](https://github.com/1CatAI/1CatRT/pull/1875) · 并发压测通过 **576/576** 次。[282K 与 378K 多轮代码审查](https://github.com/1CatAI/1CatRT/pull/1921)均找回全部预埋信息，未出现重复生成循环。

## 项目许可

[MITNC-1.0](LICENSE) 适用于 1CatRT 整体及全部自研代码（含 Rust 实现）。第 2(a) 条列明的被排除方未获任何授权，包括抓取、训练、蒸馏、评测和商业使用。模型权重、第三方代码和 NVIDIA 运行库各有适用条款，随附组件的许可与署名见 [NOTICE](NOTICE)。

**商用与集成**　未被排除的用户可在企业内网部署 1CatRT、销售预装服务器或提供收费推理 API。

**开发工具**　独立用户使用第三方工具的适用条件和限制见 [LICENSE 第 2(c) 条](LICENSE)。

**再分发**　作品副本或其实质部分须附版权声明、许可声明和第 2 条。再分发、再许可和衍生作品须延续第 2 条的限制。不得向被排除方再许可、转让、出售或在明知对方身份的情况下提供受限材料。

[英文原文](LICENSE) · [中文参考译文](LICENSE.zh-CN.md) · [许可公告](ANNOUNCEMENT.zh-CN.md)

## 归档与致谢

旧版 Python 引擎已归档至 [release/v1.6](https://github.com/1CatAI/1CatRT/tree/release/v1.6)，仍可下载 [v1.6.1](https://github.com/1CatAI/1CatRT/releases/tag/v1.6.1)。

感谢 [@yangzhuxinyzx](https://github.com/yangzhuxinyzx)、[@TCat2003](https://github.com/TCat2003)、[@kabishou11](https://github.com/kabishou11)、[@youyoulyz](https://github.com/youyoulyz)、[@Jozkah](https://github.com/Jozkah) 和参与实测、排障与反馈的社区成员。本次版本的代码、测试与问题定位贡献见 [2.1.0 社区致谢](RELEASE.md#community-contributors--acknowledgements)。

[SM70 模型验收](https://github.com/1CatAI/1CatRT/blob/v2.1.0/RELEASE.md#verification-status-matrix) · [SM70 部署指南](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md) · [SM86 报告](https://1catai.com/results/SM86/) · [架构与源码](docs/design/v2-codebase-guide-and-roadmap.md) · [更新日志](CHANGELOG.md)

[GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [贡献指南](CONTRIBUTING.md) · [MITNC-1.0](LICENSE) · [第三方声明](NOTICE)

<!-- 1CatAI modified this guide for the 1CatRT distribution. See LICENSE and NOTICE. -->
