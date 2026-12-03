<p align="center">
  <img src="assets/nebula-logo.png" alt="Nebula" width="480" />
</p>

<h3 align="center">面向大语言模型推理服务的分布式位置无关缓存框架</h3>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.09474"><img src="https://img.shields.io/badge/Nebula-Paper-b31b1b" alt="Nebula 论文" /></a>
  <a href="examples/README.md"><img src="https://img.shields.io/badge/Quick_Start-Guide-0f766e" alt="快速开始" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12-3776ab" alt="Python 3.12" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="许可证：Apache 2.0" /></a>
</p>

---

## 关于 Nebula

Nebula 是面向大语言模型推理服务的**分布式位置无关缓存（PIC）框架**。
它支持面向 RAG 和 Agent 工作负载的跨 worker 非前缀缓存复用与请求内段级 prefill 并行。
前者通过全新的缓存复用范式减少计算、提高吞吐；后者通过全新的 prefill 计算形态降低尾部 TTFT。

Nebula 将 **PIC 算法与资源管理分离**：插件化的算法后端决定缓存复用与重算方式，引擎执行层适配 PIC 前向与存储，集群控制层协调缓存容量、放置、传输及 PIC 感知调度。
Nebula 通过专用适配层和薄 fork 集成 **SGLang 与 NVIDIA Dynamo**，利用 PIC 支持高效的单机与分布式推理服务。

![Nebula 系统架构、请求执行时间线与应用定义的 PIC 分段](assets/nebula-overview.png)

## 快速开始

### 安装

需要 Ubuntu 24.04 x86_64、CUDA Toolkit 13.0.3 及兼容的 NVIDIA 驱动、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [rustup](https://rustup.rs/)。
安装构建依赖：

```sh
sudo apt-get update
sudo apt-get install -y build-essential libhwloc-dev libudev-dev pkg-config libclang-dev protobuf-compiler python3-dev cmake
```

在 Nebula 仓库根目录执行：

```sh
python3 tools/install.py
source .venv/bin/activate-nebula
```

安装入口在 Python 3.12 环境中安装[锁定的依赖](requirements/runtime.txt)，构建 [versions.json](requirements/versions.json) 指定的 [SGLang](https://github.com/redai-studio/sglang/tree/pic/nebula-sglang-v0.5.22) 和 [Dynamo](https://github.com/redai-studio/dynamo/tree/pic/nebula-dynamo-v1.6.0) fork，并安装 Nebula。

### 使用

[四类示例](examples/README.md)涵盖：

1. 使用 Naive、HYPIC、CacheBlend、A³、EPIC 或 RedKnot 的单机离线推理。
2. 单机在线服务及文本补全客户端。
3. 单机分布式 prefill/decode 服务。
4. 多机分布式服务。

模型与算法支持详见[算法指南](docs/algorithms.md)。
请准备模型权重并确保 worker 之间网络互通。

### 开发

- [架构](docs/architecture.md)：算法、引擎与集群的边界。
- [SGLang 集成](docs/integrations/sglang.md)：前向计算与存储接口约定及所有权。
- [Dynamo 集成](docs/integrations/dynamo.md)：路由、反馈与构建说明。
- [测试](tests/README.md)：依赖与针对性检查。
- [验证](docs/validation.md)：验证指南。

## 引用

Nebula 建立在位置无关缓存研究的基础上，涵盖缓存复用、缓存管理与分布式推理服务。
如果在研究中使用 Nebula，请引用 Nebula 论文及相关工作。

```bibtex
@misc{liu2026nebula,
  title         = {{Nebula}: Distributed Position-Independent Caching for LLM Serving},
  author        = {Yifei Liu and Junbin Pan and Junhao Hu and Yang Liu and Junyi Chen and Juntong Wu and Chen Chen and Haiyuan Zhao and Xiaoxu Chen and Weihang Chen},
  year          = {2026},
  eprint        = {2611.09474},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2611.09474}
}
```

<details>
<summary>相关论文</summary>

```bibtex
@inproceedings{liu2026hypic,
  title     = {{HYPIC}: Position-Independent Caching for Hybrid-Attention {LLM} Serving},
  author    = {Yifei Liu and Juntong Wu and Yang Liu and Junhao Hu and Minghao Li and Xiaoxu Chen and Weihang Chen},
  booktitle = {Proceedings of the 2026 ACM SIGOPS Annual Technical Conference},
  series    = {SIGOPS ATC 2026},
  publisher = {ACM},
  year      = {2026},
  pages     = {1990--2005},
  doi       = {10.1145/3828523.3857127},
  url       = {https://doi.org/10.1145/3828523.3857127}
}
```

</details>

## 许可证

Nebula 采用 Apache License 2.0，详见 [LICENSE](LICENSE)。
