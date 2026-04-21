# FLUX.2 Klein 4B — Training & Inference Toolkit

Minimal **DeepSpeed ZeRO-2** training (cached latents + text embeddings) and **inference** for **FLUX.2 [klein] 4B**, with optional **PEFT LoRA**.  
本仓库提供 **FLUX.2 [klein] 4B** 的 **DeepSpeed 训练**（预缓存潜变量与文本）与 **推理**，并支持 **LoRA（PEFT）**。

**Official inference reference / 官方推理与权重说明：** [black-forest-labs/flux2](https://github.com/black-forest-labs/flux2)（环境变量、Hugging Face 下载、模型族说明均以官方文档为准。）

---

## English

### Overview

- **Training:** Flow-matching on VAE latents `z` and precomputed text encoder outputs `ctx` / `ctx_ids` (no text encoder on the training path). Uses **bf16** and **DeepSpeed ZeRO-2**.
- **LoRA:** Optional; configure under `config/train_config.json` → `lora`. Checkpoints are PEFT adapter folders (`adapter_config.json` + `adapter_model.safetensors`).
- **Inference:** Text-to-image and reference-image editing, aligned with Klein 4B **distilled** sampling (**4 steps**, **guidance = 1.0**).

> **Note:** Black Forest Labs [recommend **Klein Base** or **FLUX.2 [dev]** for fine-tuning / LoRA](https://github.com/black-forest-labs/flux2) in their model table. This project defaults to the **distilled** Klein 4B weights (`FLUX.2-klein-4B`). You may set `base_checkpoint` in `config/train_config.json` (or pass a full `.safetensors` path) if you want to train from **Klein 4B Base** or another compatible checkpoint.

### Requirements

- Linux, **NVIDIA GPU**, **Python 3.10–3.12**
- **CUDA Toolkit** with **`nvcc`** on disk — DeepSpeed probes this at import time (PyTorch wheels alone are not enough). See `run_train.sh` and set `CUDA_HOME` or `FLUX2_CUDA_HOME` if needed.
- [uv](https://github.com/astral-sh/uv) (recommended) or another venv + installer

### Installation

```bash
cd flux2-trainer
uv sync
# Optional dev tools: uv sync --extra dev
```

### Model weights (official guide)

Follow **[black-forest-labs/flux2 — README](https://github.com/black-forest-labs/flux2)** for downloading weights and Hugging Face access.

This repo resolves weights in roughly this order:

| Component | Hugging Face (default) | Common env vars |
|-----------|------------------------|-----------------|
| Klein 4B flow | `black-forest-labs/FLUX.2-klein-4B` → `flux-2-klein-4b.safetensors` | `KLEIN_4B_MODEL_PATH`, or `KLEIN_4B_FINETUNED_PATH` for a full finetuned `.safetensors` |
| VAE | `black-forest-labs/FLUX.2-dev` → `ae.safetensors` | `AE_MODEL_PATH` |

You can also place files under the repo’s **`models/`** directory (create it if missing) so the loader finds them without env vars. The VAE may live at `models/ae.safetensors` or `models/ae/ae.safetensors`.

**Tip:** `models/` can be a symlink to a large disk, e.g. `ln -s /data/flux2-weights models`.

**Text encoder** for `precache.py` / `inference.py` is loaded via project code (Qwen3 path as in embedder); ensure network or local cache as needed.

#### Sample directory tree — models (under repo)

```
flux2-trainer/
└── models/                                    # flux2_models_dir(); optional but recommended offline
    ├── flux-2-klein-4b.safetensors            # Klein 4B flow (matches HF filename)
    ├── ae.safetensors                         # FLUX.2 VAE (or use subfolder below)
    └── ae/
        └── ae.safetensors                     # alternative VAE layout
```

#### Sample directory tree — dataset (`dataset_root`)

Training expects a **single flat folder** (no subfolders for image–text pairs). Put `dataset_root` in `config/train_config.json` as an **absolute path** is safest.

**Before precache:**

```
/home/you/datasets/my-flux-dataset/            # dataset_root
├── 0001.jpg
├── 0001.txt
├── 0002.png
├── 0002.txt
└── portrait_03.webp
    portrait_03.txt                            # same stem as image
```

**After `precache` (sidecar caches next to each image):**

```
/home/you/datasets/my-flux-dataset/
├── 0001.jpg
├── 0001.txt
├── 0001.flux2_cache.pt
├── 0002.png
├── 0002.txt
├── 0002.flux2_cache.pt
├── portrait_03.webp
├── portrait_03.txt
└── portrait_03.flux2_cache.pt
```

#### Sample directory tree — training outputs (`output_dir`)

`train.py` appends a timestamp to `output_dir` from config. With **LoRA** enabled you typically get:

```
flux2-trainer/runs/flux2_klein4b_ft_20260421_180530/   # example stamped run dir
├── train_config.json          # copy of the training JSON used for this run
├── lora/
│   ├── step_500/              # if save_steps reached
│   │   ├── adapter_config.json
│   │   └── adapter_model.safetensors
│   └── final/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
└── deepspeed_ckpt/            # only if save_deepspeed_checkpoint is true
```

Inference writes under `output_dir` from `config/inference.json` (default `output/`):

```
flux2-trainer/output/
├── sample_0.png
├── sample_1.png
└── ...
```

### Configuration

All JSON configs live under **`config/`**:

| File | Purpose |
|------|---------|
| `config/train_config.json` | Dataset paths, LR, LoRA, DeepSpeed-related hyperparameters consumed by `train.py` |
| `config/ds_config.json` | DeepSpeed ZeRO-2 / bf16 |
| `config/inference.json` | Width/height, `cpu_offloading`, `lora_checkpoint`, etc. |

### Dataset layout

- **Flat folder:** one image + one `.txt` caption per stem (same basename), e.g. `0001.jpg` + `0001.txt`. Only files directly under `dataset_root` are scanned.
- After **precache**, each image has a sidecar: `{stem}.flux2_cache.pt` next to the image.
- See **Sample directory tree — dataset** above for a concrete layout.

### Quick start — Training

1. Edit `config/train_config.json` (`dataset_root`, `output_dir`, `lora`, …).
2. Ensure `CUDA_HOME` (or `FLUX2_CUDA_HOME`) points to a full CUDA toolkit with `bin/nvcc`.
3. Run:

```bash
bash run_train.sh
```

Environment knobs (see `run_train.sh`):

- `NUM_GPUS`, `CUDA_VISIBLE_DEVICES`
- `SKIP_PRECACHE=1` to skip precache if caches already exist

### Quick start — Inference

```bash
uv run python inference.py --prompt "Your prompt here"
```

With LoRA (directory containing PEFT adapter files):

```bash
uv run python inference.py --prompt "Your prompt here" --lora-checkpoint /path/to/run/lora/final
```

Or set `lora_checkpoint` in `config/inference.json`. Optional: `--flow-checkpoint /path/to/weights.safetensors` for an explicit base/finetuned flow file.

### Project layout (top level)

```
config/           # train, DeepSpeed, inference JSON
model/            # Flux2 backbone, sampling
text_encoder/     # Text embedder for precache / inference
utils/            # loading, LoRA helpers, paths, …
vae/              # Autoencoder
train.py          # DeepSpeed training entry
precache.py       # Distributed cache builder
inference.py      # CLI inference
run_train.sh      # precache + train
```

---

## 中文

### 概述

- **训练：** 在 VAE 潜变量 `z` 与预计算的文本特征 `ctx` / `ctx_ids` 上做 flow matching；训练阶段不加载文本编码器。使用 **bf16** 与 **DeepSpeed ZeRO-2**。
- **LoRA：** 可选，在 `config/train_config.json` 的 `lora` 中配置；保存为 PEFT 适配器目录（含 `adapter_config.json` 与 `adapter_model.safetensors`）。
- **推理：** 文生图与参考图编辑；与 Klein 4B **蒸馏**采样一致（**4 步**，**guidance = 1.0**）。

> **说明：** 官方在 [flux2 仓库说明](https://github.com/black-forest-labs/flux2) 中建议 **微调 / LoRA** 优先考虑 **Klein Base** 或 **FLUX.2 [dev]**。本仓库默认加载的是 **蒸馏版** Klein 4B（`FLUX.2-klein-4B`）。若你使用 **Klein 4B Base** 等权重，可在 `config/train_config.json` 中设置 `base_checkpoint` 指向对应 `.safetensors`。

### 环境要求

- Linux，**NVIDIA GPU**，**Python 3.10–3.12**
- 安装 **CUDA Toolkit** 且存在 **`nvcc`**（DeepSpeed 导入时会检测）。若未自动找到，请设置 `CUDA_HOME` 或 `FLUX2_CUDA_HOME`（参见 `run_train.sh`）。
- 推荐使用 [uv](https://github.com/astral-sh/uv) 安装依赖。

### 安装

```bash
cd flux2-trainer
uv sync
```

### 模型权重下载（以官方为准）

权重下载、Hugging Face 登录与模型族说明请优先阅读：**[black-forest-labs/flux2](https://github.com/black-forest-labs/flux2)** 的 README（含 `FLUX2_MODEL_PATH`、`AE_MODEL_PATH`、`KLEIN_4B_MODEL_PATH` 等环境变量说明）。

本仓库加载逻辑概要：

| 组件 | 默认 Hugging Face | 常用环境变量 |
|------|-------------------|--------------|
| Klein 4B flow | `black-forest-labs/FLUX.2-klein-4B` → `flux-2-klein-4b.safetensors` | `KLEIN_4B_MODEL_PATH`；全量微调后的单文件可用 `KLEIN_4B_FINETUNED_PATH` |
| VAE | `black-forest-labs/FLUX.2-dev` → `ae.safetensors` | `AE_MODEL_PATH` |

也可在仓库下创建 **`models/`**（可不存在，需自行新建或软链接），放入权重文件以便离线加载。Flow 建议文件名为 `flux-2-klein-4b.safetensors`。VAE 可为 `models/ae.safetensors` 或 `models/ae/ae.safetensors`。

**提示：** 若权重放在另一块盘，可将 `models` 链过去，例如：`ln -s /data/flux2-weights models`。

`precache.py` 与 `inference.py` 使用的文本编码器由项目内代码加载，请保证网络或本地缓存可用。

#### 示例目录树 — 模型（仓库内）

```
flux2-trainer/
└── models/                                    # 由 utils/paths.py 解析；可选，推荐离线时使用
    ├── flux-2-klein-4b.safetensors            # Klein 4B flow（与 HF 文件名一致）
    ├── ae.safetensors                         # FLUX.2 VAE（或使用下一级目录）
    └── ae/
        └── ae.safetensors                     # VAE 的另一种摆放方式
```

#### 示例目录树 — 数据集（`dataset_root`）

训练数据必须是**单层扁平目录**（不会在子文件夹里配对图文）。`config/train_config.json` 里的 `dataset_root` 建议用**绝对路径**。

**precache 之前：**

```
/home/you/datasets/my-flux-dataset/            # dataset_root
├── 0001.jpg
├── 0001.txt
├── 0002.png
├── 0002.txt
├── portrait_03.webp
└── portrait_03.txt                            # 与图片同主文件名（不含扩展名）
```

**precache 之后（每张图旁多一个缓存）：**

```
/home/you/datasets/my-flux-dataset/
├── 0001.jpg
├── 0001.txt
├── 0001.flux2_cache.pt
├── 0002.png
├── 0002.txt
├── 0002.flux2_cache.pt
├── portrait_03.webp
├── portrait_03.txt
└── portrait_03.flux2_cache.pt
```

#### 示例目录树 — 训练输出（`output_dir`）

`train.py` 会在配置的 `output_dir` 名字后追加时间戳。启用 **LoRA** 时典型结构如下：

```
flux2-trainer/runs/flux2_klein4b_ft_20260421_180530/   # 示例：带时间戳的 run 目录
├── train_config.json          # 本次 run 使用的训练配置副本
├── lora/
│   ├── step_500/              # 到达 save_steps 时
│   │   ├── adapter_config.json
│   │   └── adapter_model.safetensors
│   └── final/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
└── deepspeed_ckpt/            # 仅当 save_deepspeed_checkpoint 为 true
```

推理结果默认写在 `config/inference.json` 的 `output_dir`（例如 `output/`）：

```
flux2-trainer/output/
├── sample_0.png
├── sample_1.png
└── ...
```

### 配置文件

统一放在 **`config/`**：

| 文件 | 用途 |
|------|------|
| `config/train_config.json` | 数据集、学习率、LoRA、训练相关超参 |
| `config/ds_config.json` | DeepSpeed ZeRO-2 / bf16 |
| `config/inference.json` | 分辨率、`cpu_offloading`、LoRA 路径等 |

### 数据目录格式

- **单层扁平目录：** 每张图对应同主文件名的 `.txt`，例如 `0001.jpg` 与 `0001.txt`。仅在 `dataset_root` 下直接扫描文件，不使用子目录配对。
- 运行 **precache** 后，每张图旁生成 `{主文件名}.flux2_cache.pt`。
- 具体示例见上文 **示例目录树 — 数据集**。

### 快速开始 — 训练

1. 编辑 `config/train_config.json`（`dataset_root`、`output_dir`、`lora` 等）。
2. 确认 `CUDA_HOME`（或 `FLUX2_CUDA_HOME`）指向带 `bin/nvcc` 的 CUDA Toolkit。
3. 执行：

```bash
bash run_train.sh
```

可选环境变量（见 `run_train.sh`）：`NUM_GPUS`、`CUDA_VISIBLE_DEVICES`；已有缓存时可设 `SKIP_PRECACHE=1` 跳过 precache。

### 快速开始 — 推理

```bash
uv run python inference.py --prompt "你的提示词"
```

使用 LoRA（指向含 PEFT 适配器文件的**目录**）：

```bash
uv run python inference.py --prompt "你的提示词" --lora-checkpoint /path/to/run/lora/final
```

也可在 `config/inference.json` 中填写 `lora_checkpoint`。需要指定基座/全量微调权重时，可加 `--flow-checkpoint /path/to/xxx.safetensors`。

### 仓库顶层结构（节选）

```
config/           # 训练、DeepSpeed、推理 JSON
model/            # Flux2 与采样
text_encoder/     # 文本编码（precache / 推理）
utils/            # 权重加载、LoRA、路径等
vae/              # 自编码器
train.py          # DeepSpeed 训练入口
precache.py       # 分布式预缓存
inference.py      # 推理 CLI
run_train.sh      # precache + 训练
```

---

## Citation / 引用

If you use FLUX.2 models or the official codebase, cite as in the [flux2 repository](https://github.com/black-forest-labs/flux2).  
使用 FLUX.2 官方模型与代码时，请按 [flux2 仓库](https://github.com/black-forest-labs/flux2) 中的引用信息致谢。
