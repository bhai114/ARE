# Adaptive Robust Estimator for Multi-Agent Reinforcement Learning

<p align="center">
  <b>中文</b> | <a href="./README.md">English</a>
</p>

<p align="center">
  <img src="framework.png" alt="ARE 框架图" width="90%">
</p>

## 概述

本仓库是论文 **"Adaptive Robust Estimator for Multi-Agent Reinforcement Learning"** 的官方代码实现。

ARE 提出了一种面向大语言模型（LLM）多智能体强化学习的鲁棒优势估计框架。核心思想是利用 **GNC-ADAPT（基于自适应损失的渐进非凸优化）** 结合 **Median of Means（中位数均值，MoM）**，实现鲁棒的奖励归一化，从而有效抵御训练过程中的噪声或被污染的奖励信号。

该框架支持 **多智能体交互范式**，两个 LLM 通过三阶段流程协作解决问题：

1. **想法分享（Idea Sharing）** — 每个智能体独立生成各自的解答。
2. **想法评估（Idea Evaluation）** — 每个智能体评估对方的解答，分析其推理的优势和不足。
3. **想法优化（Idea Refinement）** — 每个智能体基于交叉评估生成优化后的最终答案。

## 主要特性

- **鲁棒优势估计**：基于 GNC-ADAPT-MoM 的估计器，对奖励噪声（如 Cauchy 离群噪声）具有强鲁棒性。
- **多智能体协作**：两个异构 LLM（如 Llama-3.1-8B + Qwen-2.5-7B）通过结构化辩论进行交互。
- **双截断 PPO**：增强的策略优化方法，采用双截断机制提升训练稳定性。
- **分布式训练**：基于 Ray 的分布式架构，集成 DeepSpeed ZeRO-3 与 vLLM 高效推理引擎。
- **奖励噪声注入**：可配置的噪声模型（Cauchy 尖峰噪声），用于鲁棒性评估。

## 项目结构

```
ARE_v1_noise_draw/
├── framework.png                          # 框架概览图
├── requirements.txt                       # Python 依赖
├── data/
│   └── MATH/
│       ├── Train.jsonl                    # 训练数据
│       └── Valid.jsonl                    # 验证数据
├── examples/
│   └── scripts/
│       └── train_ilr_group1_noise_llama8b_qwen7b.sh   # 主训练脚本
└── openrlhf/
    ├── cli/
    │   ├── train_ilr_ray.py               # 训练入口
    │   └── datasets/
    │       └── ilr_prompts_dataset.py     # 提示词数据集
    ├── models/
    │   ├── ilr_actor.py                   # Actor 模型
    │   ├── loss.py                        # 损失函数（PolicyLoss、ValueLoss 等）
    │   └── model.py                       # 基础模型定义
    ├── trainer/
    │   ├── ilr_trainer.py                 # ILR 训练器（Ray 远程）
    │   ├── ppo_utils/
    │   │   ├── ilr_experience_maker.py    # 经验生成器（含鲁棒估计）
    │   │   ├── kl_controller.py           # KL 散度控制器
    │   │   └── replay_buffer.py           # 经验回放缓冲区
    │   └── ray/
    │       ├── ilr_launcher.py            # Ray Actor 组启动器
    │       ├── ilr_actor.py               # Ray Actor 模型封装
    │       ├── vllm_engine.py             # vLLM 引擎集成
    │       └── vllm_worker_wrap.py        # vLLM Worker 封装
    └── utils/
        ├── deepspeed/
        │   └── ilr_deepspeed.py           # DeepSpeed 策略
        ├── processor.py                   # 文本处理器（答案提取）
        └── utils.py                       # 通用工具函数
```

## 安装

### 环境要求

- Python >= 3.10
- CUDA >= 12.1
- 8 张 NVIDIA GPU（推荐 80GB 显存，如 A100/H100）

### 安装依赖

```bash
pip install -r requirements.txt
```

> **注意**：`flash-attn` 和 `torch` 在 `requirements.txt` 中被注释掉，请根据您的 CUDA 版本单独安装：
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> pip install flash-attn --no-build-isolation
> ```

## 快速开始

### 1. 准备模型

下载所需的预训练模型：
- [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [AceMath-7B-RM](https://huggingface.co/nvidia/AceMath-7B-RM)（奖励模型）

### 2. 配置训练参数

编辑训练脚本，设置本地模型路径：

```bash
vim examples/scripts/train_ilr_group1_noise_llama8b_qwen7b.sh
```

需要修改的关键参数：
- `--pretrain_llm1`：Llama-3.1-8B-Instruct 模型路径
- `--pretrain_llm2`：Qwen2.5-7B-Instruct 模型路径
- `--reward_pretrain`：AceMath-7B-RM 奖励模型路径
- `--prompt_data`：训练数据路径
- `--eval_ability_file`：验证数据路径

### 3. 启动训练

```bash
bash examples/scripts/train_ilr_group1_noise_llama8b_qwen7b.sh
```

该脚本将执行以下操作：
1. 在单节点 8 GPU 上启动 Ray 集群。
2. 启动多智能体训练，Llama-8B 作为智能体 1，Qwen-7B 作为智能体 2。
3. 向奖励信号中注入 Cauchy 离群噪声（可配置）。
4. 根据验证集最佳准确率保存模型检查点。

### 训练参数配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NOISE_TYPE` | `outlier` | 噪声类型（Cauchy 离群噪声） |
| `GROUP_PROB` | `0.2` | 组污染概率 |
| `CAUCHY_GAMMA` | `1.0` | Cauchy 分布尺度参数 |
| `SPIKE_SCALE` | `10.0` | 尖峰缩放系数 |
| `SPIKE_CLIP` | `10.0` | 尖峰最大截断值 |
| `NOISE_TARGET` | `argmax` | 目标模式（`argmax` / `random`） |
| `--advantage_estimator` | `ilr` | 优势估计器（ARE 方法） |
| `--n_samples_per_prompt` | `4` | 每个提示的采样数（用于组归一化） |
| `--temperature` | `0.5` | 生成温度 |

## 算法细节

### 鲁棒优势估计（ILR）

ARE 优势估计器将 GRPO 中的标准组归一化替换为鲁棒处理流程：

1. **Median of Means（中位数均值，MoM）**：将奖励样本划分为 √N 个组，在每个组内计算鲁棒均值，然后取各组估计的中位数。
2. **GNC-ADAPT**：在每个组内，使用基于自适应损失的渐进非凸优化方法，迭代降低离群奖励的权重。
3. **鲁棒标准差**：使用中位绝对偏差（MAD）乘以 1.4826 的缩放因子来估计鲁棒方差。

### 多智能体交互

两个智能体在每个训练步骤中通过结构化的三阶段协议进行交互。两个智能体的策略基于各自的 KL 惩罚系数和学习率独立更新，同时共享同一个奖励模型。

## 致谢

本项目基于 [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) 构建。感谢其优秀的 RLHF 训练开源框架。

## 引用

```bibtex
@article{are2025,
  title={Adaptive Robust Estimator for Multi-Agent Reinforcement Learning},
  author={},
  year={2025}
}
```

## 许可证

本项目基于 [Apache 2.0 许可证](LICENSE) 发布。
