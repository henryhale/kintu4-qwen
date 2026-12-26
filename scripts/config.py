import os
from dataclasses import dataclass, field

# Standard and K-quant variants
STANDARD_QUANTS = [
    "Q8_0", "Q6_K", "Q4_K_M",
    "Q4_K_S", "Q4_1", "Q4_0",
]

# I-quants (benefit heavily from --imatrix)
I_QUANTS = ["IQ4_NL", "IQ4_XS"]


@dataclass
class Config:

    base_model: str = "Qwen/Qwen2.5-0.5B"
    chat_tokenizer: str = "Qwen/Qwen2.5-0.5B-Instruct"  # Instruct tokenizer, so the Qwen ChatML chat_template is present
    attn_implementation: str = "sdpa"

    cpt_data_dir: str = "data/cpt"
    sft_data_dir: str = "data/sft"
    cpt_output_dir: str = "outputs/cpt"
    sft_output_dir: str = "outputs/sft"
    export_dir: str = "outputs"

    llama_cpp_dir: str = "~/.cache/llama.cpp"  # tool checkout and build, kept out of export_dir so it is never saved with the exports

    test_size: float = 0.02
    num_proc: int = os.cpu_count()
    cpt_block_size: int = 1024
    sft_max_len: int = 1024

    batch_size: int = 2
    eval_batch_size: int = 2
    grad_accum_steps: int = 16  # per GPU: 2 x 16 x 2 GPUs = 64 seqs per step
    optim: str = "adamw_bnb_8bit"
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 500
    eval_interval: int = 500
    save_interval: int = 200
    save_total_limit: int = 2
    report_to: str = "none"

    cpt_epochs: float = 1.0
    cpt_lr: float = 1e-4
    cpt_log_interval: int = 20

    sft_epochs: float = 1.0  # set to 2+
    sft_lr: float = 3e-5
    sft_log_interval: int = 25
    sft_pad_to_multiple_of: int = 8

    llama_cpp_repo: str = "https://github.com/ggerganov/llama.cpp.git"
    gguf_name: str = "kintu-qwen2.5-0.5b"
    gguf_quants: list[str] = field(default_factory=lambda: STANDARD_QUANTS + I_QUANTS)
    imatrix_ctx: int = 512
    imatrix_chunks: int = 40
    threads: int = os.cpu_count()

    seed: int = 42
