import argparse
import random
from itertools import chain
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

from config import Config
from common import free

C = Config()
p = argparse.ArgumentParser(description="Build and pack the continual pretraining dataset")
p.add_argument("--tokenizer", default=C.base_model, help="tokenizer of the model you will train")
p.add_argument("--block-size", type=int, default=C.cpt_block_size, help="tokens per packed training block")
p.add_argument("--out-dir", default=C.cpt_data_dir)
p.add_argument("--seed", type=int, default=C.seed)
p.add_argument("--test-size", type=float, default=C.test_size, help="eval fraction")
p.add_argument("--num-proc", type=int, default=C.num_proc, help="worker processes for tokenizing and packing")
args = p.parse_args()
random.seed(args.seed)

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
EOS = tokenizer.eos_token or "<|endoftext|>"

texts = []

print("1/6 Loading henryhale/luganda-news...")
ds_news = load_dataset("henryhale/luganda-news", split="train")
for r in ds_news:
    body = (r.get("text") or "").strip()
    title = (r.get("title") or "").strip()
    if len(body) > 120:
        texts.append(f"{title}\n\n{body}" if title else body)
print(f"  Total docs so far: {len(texts)}")

print("2/6 Streaming HuggingFaceFW/fineweb-2 [lug_Latn]...")
ds_fw = load_dataset("HuggingFaceFW/fineweb-2", "lug_Latn", split="train", streaming=True)
count = 0
for r in ds_fw:
    t = (r.get("text") or "").strip()
    if r.get("language_score", 1.0) >= 0.85 and len(t) > 150:
        texts.append(t)
        count += 1
        if count >= 40_000:
            break
print(f"  Added {count} FineWeb-2 docs.")

print("3/6 Streaming henryhale/luganda-simplestories...")
ds_stories = load_dataset("henryhale/luganda-simplestories", split="train", streaming=True)
count = 0
for r in ds_stories:
    t = (r.get("text") or "").strip()
    if len(t) > 100:
        texts.append(t)
        count += 1
        if count >= 80_000:
            break
print(f"  Added {count} SimpleStories docs.")

print("4/6 Loading wikimedia/wikipedia [20231101.lg] (non-stubs)...")
ds_wiki_lg = load_dataset("wikimedia/wikipedia", "20231101.lg", split="train")
count = 0
for r in ds_wiki_lg:
    t = (r.get("text") or "").strip()
    if len(t) > 250 and "Stub" not in t[:60]:
        texts.append(f"{r.get('title', '')}\n\n{t}".strip())
        count += 1
print(f"  Added {count} Luganda Wikipedia articles.")

print("5/6 Adding bilingual alignment blocks (translation)...")
pair_lines = []
ds_trans = load_dataset("henryhale/english-luganda-translation", split="train", streaming=True)
for i, r in enumerate(ds_trans):
    if i >= 25_000:
        break
    eng = (r.get("english") or "").strip()
    lug = (r.get("luganda") or "").strip()
    if eng and lug:
        if random.random() < 0.5:
            pair_lines.append(f"English: {eng}\nLuganda: {lug}")
        else:
            pair_lines.append(f"Luganda: {lug}\nEnglish: {eng}")

# Group 10 parallel pairs per document so chunks have dense cross-lingual context
random.shuffle(pair_lines)
for i in range(0, len(pair_lines), 10):
    texts.append("\n\n".join(pair_lines[i:i+10]))
print(f"  Added {len(pair_lines)} parallel pairs.")

print("6/6 Streaming English Replay (wikimedia/wikipedia [20231101.en], 15k docs)...")
ds_wiki_en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
count = 0
for r in ds_wiki_en:
    t = (r.get("text") or "").strip()
    if len(t) > 400:
        texts.append(t[:3500])  # Cap ultra-long English articles
        count += 1
        if count >= 15_000:
            break
print(f"  Added {count} English replay docs.")

print(f"\nShuffling {len(texts)} total documents & tokenizing...")
random.shuffle(texts)
raw_ds = Dataset.from_dict({"text": texts})
free("texts", "pair_lines", "ds_news", "ds_fw", "ds_stories", "ds_wiki_lg", "ds_trans", "ds_wiki_en")

def tokenize_fn(batch):
    # append EOS so packed documents don't bleed into one another
    docs = [t + EOS for t in batch["text"]]
    return tokenizer(docs, add_special_tokens=False)

tok_ds = raw_ds.map(tokenize_fn, batched=True, batch_size=1000, remove_columns=["text"], num_proc=args.num_proc)

def pack_fn(examples):
    concatenated = {k: list(chain(*examples[k])) for k in examples.keys()}
    total_len = (len(concatenated["input_ids"]) // args.block_size) * args.block_size
    result = {
        k: [t[i : i + args.block_size] for i in range(0, total_len, args.block_size)]
        for k, t in concatenated.items()
    }
    result["labels"] = result["input_ids"].copy()
    return result

packed_ds = tok_ds.map(pack_fn, batched=True, batch_size=1000, num_proc=args.num_proc)

free("raw_ds", "tok_ds")

split_ds = packed_ds.train_test_split(test_size=args.test_size, seed=args.seed)

total_tokens = len(split_ds["train"]) * args.block_size

print(f"\nDone! Train blocks: {len(split_ds['train'])} (~{total_tokens / 1e6:.1f}M tokens), Eval blocks: {len(split_ds['test'])}")

split_ds.save_to_disk(args.out_dir)

print(f"Saved packed dataset to {args.out_dir}")
