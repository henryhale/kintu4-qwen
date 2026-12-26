import argparse
import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

from config import Config

C = Config()

def parse_args():
    p = argparse.ArgumentParser(description="Stage 2 chat SFT on all available GPUs (run with torchrun)")
    p.add_argument("--model", default=f"{C.cpt_output_dir}/final", help="CPT checkpoint dir or Hub repo ID")
    p.add_argument("--tokenizer", default=C.chat_tokenizer)
    p.add_argument("--data-dir", default=C.sft_data_dir)
    p.add_argument("--output-dir", default=C.sft_output_dir)
    p.add_argument("--epochs", type=float, default=C.sft_epochs)
    p.add_argument("--batch-size", type=int, default=C.batch_size)
    p.add_argument("--grad-accum", type=int, default=C.grad_accum_steps,
                   help="per GPU, so the effective batch grows with the GPU count")
    p.add_argument("--optim", default=C.optim, help="e.g. adamw_torch_fused without bitsandbytes")
    p.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing: faster, more memory")
    p.add_argument("--lr", type=float, default=C.sft_lr)
    p.add_argument("--warmup-steps", type=int, default=C.warmup_steps)
    p.add_argument("--logging-steps", type=int, default=C.sft_log_interval)
    p.add_argument("--eval-steps", type=int, default=C.eval_interval)
    p.add_argument("--save-steps", type=int, default=C.save_interval)
    p.add_argument("--save-total-limit", type=int, default=C.save_total_limit)
    return p.parse_args()

def main():
    args = parse_args()

    print("\n> loading from disk")
    ds = load_from_disk(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        attn_implementation=C.attn_implementation,
    )
    model.config.use_cache = False

    print("\n> start collator")
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=C.sft_pad_to_multiple_of,
        label_pad_token_id=-100,
    )

    world_size = int(os.environ.get("WORLD_SIZE", 1))  # number of GPU processes torchrun started
    grad_accum = args.grad_accum
    bf16 = torch.cuda.get_device_capability()[0] >= 8  # Ampere+; is_bf16_supported() is True on T4 via emulation
    print(f"\n> {world_size} GPU(s), grad accum {grad_accum} = {args.batch_size * world_size * grad_accum} convs/step, "
          f"{'bf16' if bf16 else 'fp16'}")

    print("\n> set training args")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=C.eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=C.lr_scheduler,
        warmup_steps=args.warmup_steps,
        weight_decay=C.weight_decay,
        max_grad_norm=C.grad_clip,
        bf16=bf16,
        fp16=not bf16,
        optim=args.optim,
        gradient_checkpointing=not args.no_grad_ckpt,
        ddp_find_unused_parameters=False,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=C.report_to,
    )

    print("\n> start trainer")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=collator,
    )
    print("\n> training start...")

    trainer.train()

    print("\n> training complete!!!")

    if trainer.is_world_process_zero():
        final_dir = os.path.join(args.output_dir, "final")
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"Saved SFT chat model to {final_dir}")

if __name__ == "__main__":
    main()
