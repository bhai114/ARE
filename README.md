# Adaptive Robust Estimator for Multi-Agent Reinforcement Learning

<p align="center">
  <a href="./README_zh.md">中文</a> | <b>English</b>
</p>

<p align="center">
  <img src="framework.png" alt="ARE Framework" width="90%">
</p>

## Overview

This is the official code repository for the paper **"Adaptive Robust Estimator for Multi-Agent Reinforcement Learning"**.

ARE introduces a robust advantage estimation framework for multi-agent reinforcement learning with large language models (LLMs). The key idea is to leverage **GNC-ADAPT (Graduated Non-Convexity with Adaptive Loss)** combined with **Median of Means (MoM)** to achieve robust reward normalization, effectively mitigating the impact of noisy or corrupted reward signals during training.

The framework supports a **multi-agent interaction paradigm** where two LLMs collaboratively solve problems through a three-phase process:

1. **Idea Sharing** — Each agent independently generates its solution.
2. **Idea Evaluation** — Each agent evaluates the other's solution, identifying strengths and weaknesses.
3. **Idea Refinement** — Each agent produces a refined answer based on the cross-evaluation.

## Key Features

- **Robust Advantage Estimation**: GNC-ADAPT-MoM-based estimator resilient to reward noise (e.g., Cauchy outlier noise).
- **Multi-Agent Collaboration**: Two heterogeneous LLMs (e.g., Llama-3.1-8B + Qwen-2.5-7B) interact through structured debate.
- **Dual-Clip PPO**: Enhanced policy optimization with dual-clip mechanism for training stability.
- **Distributed Training**: Ray-based architecture with DeepSpeed ZeRO-3 and vLLM for efficient generation.
- **Reward Noise Injection**: Configurable noise models (Cauchy spike) for robustness evaluation.

## Project Structure

```
ARE_v1_noise_draw/
├── framework.png                          # Framework overview figure
├── requirements.txt                       # Python dependencies
├── data/
│   └── MATH/
│       ├── Train.jsonl                    # Training data
│       └── Valid.jsonl                    # Validation data
├── examples/
│   └── scripts/
│       └── train_ilr_group1_noise_llama8b_qwen7b.sh   # Main training script
└── openrlhf/
    ├── cli/
    │   ├── train_ilr_ray.py               # Training entry point
    │   └── datasets/
    │       └── ilr_prompts_dataset.py     # Prompt dataset
    ├── models/
    │   ├── ilr_actor.py                   # Actor model
    │   ├── loss.py                        # Loss functions (PolicyLoss, ValueLoss, etc.)
    │   └── model.py                       # Base model definitions
    ├── trainer/
    │   ├── ilr_trainer.py                 # ILR Trainer (Ray remote)
    │   ├── ppo_utils/
    │   │   ├── ilr_experience_maker.py    # Experience maker with robust estimation
    │   │   ├── kl_controller.py           # KL divergence controller
    │   │   └── replay_buffer.py           # Experience replay buffer
    │   └── ray/
    │       ├── ilr_launcher.py            # Ray actor group launcher
    │       ├── ilr_actor.py               # Ray actor model wrapper
    │       ├── vllm_engine.py             # vLLM engine integration
    │       └── vllm_worker_wrap.py        # vLLM worker wrapper
    └── utils/
        ├── deepspeed/
        │   └── ilr_deepspeed.py           # DeepSpeed strategy
        ├── processor.py                   # Text processor (answer extraction)
        └── utils.py                       # General utilities
```

## Installation

### Prerequisites

- Python >= 3.10
- CUDA >= 12.1
- 8× NVIDIA GPUs (80GB VRAM recommended, e.g., A100/H100)

### Setup

```bash
pip install -r requirements.txt
```

> **Note**: `flash-attn` and `torch` are commented out in `requirements.txt`. Install them separately based on your CUDA version:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> pip install flash-attn --no-build-isolation
> ```

## Quick Start

### 1. Prepare Models

Download the required pretrained models:
- [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [AceMath-7B-RM](https://huggingface.co/nvidia/AceMath-7B-RM) (Reward Model)

### 2. Configure Training

Edit the training script to set your local model paths:

```bash
vim examples/scripts/train_ilr_group1_noise_llama8b_qwen7b.sh
```

Key parameters to modify:
- `--pretrain_llm1`: Path to Llama-3.1-8B-Instruct
- `--pretrain_llm2`: Path to Qwen2.5-7B-Instruct
- `--reward_pretrain`: Path to AceMath-7B-RM
- `--prompt_data`: Path to training data
- `--eval_ability_file`: Path to validation data

### 3. Run Training

```bash
bash examples/scripts/train_ilr_group1_noise_llama8b_qwen7b.sh
```

This will:
1. Start a Ray cluster on a single node with 8 GPUs.
2. Launch multi-agent training with Llama-8B (Agent 1) and Qwen-7B (Agent 2).
3. Inject Cauchy outlier noise (configurable) into rewards.
4. Save checkpoints based on best validation accuracy.

### Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NOISE_TYPE` | `outlier` | Noise type (Cauchy outlier) |
| `GROUP_PROB` | `0.2` | Group contamination probability |
| `CAUCHY_GAMMA` | `1.0` | Cauchy distribution scale |
| `SPIKE_SCALE` | `10.0` | Spike scaling coefficient |
| `SPIKE_CLIP` | `10.0` | Maximum spike clipping value |
| `NOISE_TARGET` | `argmax` | Target mode (`argmax` / `random`) |
| `--advantage_estimator` | `ilr` | Advantage estimator (ARE method) |
| `--n_samples_per_prompt` | `4` | Samples per prompt for group normalization |
| `--temperature` | `0.5` | Generation temperature |

## Algorithm Details

### Robust Advantage Estimation (ILR)

The ARE advantage estimator replaces the standard group normalization in GRPO with a robust pipeline:

1. **Median of Means (MoM)**: Splits reward samples into √N groups, computes per-group robust means, then takes the median.
2. **GNC-ADAPT**: Within each group, uses Graduated Non-Convexity with Adaptive Loss to iteratively downweight outlier rewards.
3. **Robust Standard Deviation**: Uses the Median Absolute Deviation (MAD) scaled by 1.4826 for robust variance estimation.

### Multi-Agent Interaction

The two agents interact through a structured three-phase protocol per training step. Both agents' policies are updated independently using their respective KL penalties and learning rates, while sharing the same reward model.

## Acknowledgements

This project is built upon [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF). We gratefully acknowledge their excellent open-source framework for RLHF training.

## Citation

```bibtex
@article{are2025,
  title={Adaptive Robust Estimator for Multi-Agent Reinforcement Learning},
  author={},
  year={2025}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
