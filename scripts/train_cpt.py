import argparse
import os
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    default_data_collator,
)

def parse_args():
    p = argparse.ArgumentParser(description="Stage 1 continual pretraining on 2x T4 (run with torchrun)")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="base model and tokenizer: dir or Hub repo ID")
    p.add_argument("--data-dir", default="/kaggle/working/cpt_data")
    p.add_argument("--output-dir", default="/kaggle/working/qwen25-0.5b-luganda-cpt")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)  # 2 * 16 * 2 GPUs = 64 seqs (65,536 tokens/step)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=2)
    return p.parse_args()

def main():
    args = parse_args()

    print("\n> loading from disk")
    ds = load_from_disk(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",  # Required for Turing T4 GPUs
    )
    model.config.use_cache = False  # Required when gradient_checkpointing=True

    print("\n> set training args")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        fp16=True,                      # NEVER bf16 on T4
        optim="adamw_bnb_8bit",
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
    )

    print("\n> start trainer")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=default_data_collator,
    )
    print("\n> training start...")

    trainer.train()

    print("\n> training complete!!!")

    if trainer.is_world_process_zero():
        final_dir = os.path.join(args.output_dir, "final")
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"Saved CPT model to {final_dir}")

if __name__ == "__main__":
    main()
