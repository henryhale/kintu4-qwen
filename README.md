# kintu4-qwen

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Kintu--4.0--Qwen2.5--0.5B--Instruct-yellow)](https://huggingface.co/henryhale/Kintu-4.0-Qwen2.5-0.5B-Instruct)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://kintu4-qwen-ufhp6ghrfu9vmqzu3xjyed.streamlit.app/)

Luganda + English chat model from `Qwen/Qwen2.5-0.5B`: continual pretraining (CPT), chat fine-tuning (SFT), then GGUF export for small devices.

## Live demo

:rocket: [**Chat with Kintu-4.0**](https://kintu4-qwen-ufhp6ghrfu9vmqzu3xjyed.streamlit.app/)

## Setup

```bash
git clone https://github.com/henryhale/kintu4-qwen.git
cd kintu4-qwen
pip install -U torch transformers datasets accelerate bitsandbytes
```

GGUF export also needs `git`, `cmake` and a C++ compiler.

## Run

Run from the repo root. Each step reads what the previous one wrote.

```bash
# 1. Pretraining data -> data/cpt
python scripts/prepare_cpt_data.py

# 2. Continual pretraining on all GPUs -> outputs/cpt/final
torchrun --nproc_per_node=gpu scripts/train_cpt.py

# 3. Chat data -> data/sft
python scripts/prepare_sft_data.py

# 4. Chat fine-tuning -> outputs/sft/final
torchrun --nproc_per_node=gpu scripts/train_sft.py

# 5. GGUF files -> outputs/gguf
python scripts/export_gguf.py
```

## Chat app

Try it [online](https://kintu4-qwen-ufhp6ghrfu9vmqzu3xjyed.streamlit.app/), or run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

## Options

Defaults live in `scripts/config.py`. Override any of them with flags; see `--help` on each script.

```bash
torchrun --nproc_per_node=gpu scripts/train_sft.py --model path/to/cpt/checkpoint --epochs 2
python scripts/export_gguf.py --quants Q8_0 Q4_K_M IQ4_XS
```

- Precision is picked per GPU: bf16 on Ampere or newer, fp16 otherwise.
- Effective batch = `--batch-size` x `--grad-accum` x GPU count.
- No bitsandbytes? Add `--optim adamw_torch_fused`.
- llama.cpp is built in `/tmp/llama.cpp`
