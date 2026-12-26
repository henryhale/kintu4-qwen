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

def parse_args():
    p = argparse.ArgumentParser(description="Stage 2 chat SFT on 2x T4 (run with torchrun)")
    p.add_argument("--model", default="/kaggle/input/notebooks/henrysml/kllm-01-base/qwen25-0.5b-luganda-cpt/checkpoint-943/",
                   help="CPT checkpoint dir or Hub repo ID")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--data-dir", default="/kaggle/working/sft_data")
    p.add_argument("--output-dir", default="/kaggle/working/qwen25-0.5b-luganda-chat")
    p.add_argument("--epochs", type=float, default=1.0)  # set to 2+
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)  # 2 * 16 * 2 GPUs = 64 convs/step
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=2)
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
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    print("\n> start collator")
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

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
        fp16=True,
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
