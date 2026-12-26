import argparse
import ast
import random
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

from config import Config
from common import free

C = Config()
p = argparse.ArgumentParser(description="Build the chat SFT dataset with assistant-only loss masking")
p.add_argument("--tokenizer", default=C.chat_tokenizer, help="must have a ChatML chat template")
p.add_argument("--max-len", type=int, default=C.sft_max_len, help="max tokens per conversation (longer ones are cut)")
p.add_argument("--out-dir", default=C.sft_data_dir)
p.add_argument("--seed", type=int, default=C.seed)
p.add_argument("--test-size", type=float, default=C.test_size, help="eval fraction")
args = p.parse_args()
random.seed(args.seed)

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
IM_START_ASST = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
IM_END = tokenizer.convert_tokens_to_ids("<|im_end|>")

SYS_PROMPTS = [
    "You are a helpful, friendly assistant fluent in Luganda and English. Reply naturally in the user's language, including mixed Luganda-English (Luglish) when appropriate.",
    "Oli muyambi wa mikwano ayogera Oluganda n'Olungereza obulungi. Ddamu mu ngeri eya bulijjo.",
    "",  # Train ~1/3 without system prompt so it works even if an app sends none
]

def safe_parse_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return []
    return []

def normalize_dialogue(turns):
    """Ensure strict user -> assistant alternation and non-empty strings."""
    cleaned = []
    for t in turns:
        role = (t.get("role") or "").strip().lower()
        content = (t.get("content") or "").strip()
        if not content or role not in ("user", "assistant"):
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"] += "\n" + content
        else:
            cleaned.append({"role": role, "content": content})

    # Must start with user and end with assistant
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    while cleaned and cleaned[-1]["role"] != "assistant":
        cleaned.pop()

    if len(cleaned) < 2:
        return None

    sys_p = random.choice(SYS_PROMPTS)
    if sys_p:
        return [{"role": "system", "content": sys_p}] + cleaned
    return cleaned

conversations = []

# 1. henryhale/luganda-lima (685 high-quality natural Luganda chats -> upsample 4x)
print("1/6 Loading henryhale/luganda-lima (upsampled 4x)...")
ds_lima = load_dataset("henryhale/luganda-lima", split="train")
lima_count = 0
for r in ds_lima:
    msgs = normalize_dialogue(safe_parse_list(r.get("messages")))
    if msgs:
        for _ in range(4):
            conversations.append(msgs)
        lima_count += 1
print(f"  Added {lima_count} unique chats ({lima_count*4} total).")

# 2. henryhale/english-daily-dialogues-10k-luganda (7.8k daily conversations)
print("2/6 Loading henryhale/english-daily-dialogues-10k-luganda...")
ds_dd = load_dataset("henryhale/english-daily-dialogues-10k-luganda", split="train")
dd_count = 0
for r in ds_dd:
    raw_turns = safe_parse_list(r.get("turns"))
    if not raw_turns:
        continue
    first_spk = raw_turns[0].get("speaker", "A")
    mapped = []
    for t in raw_turns:
        role = "user" if t.get("speaker") == first_spk else "assistant"
        mapped.append({"role": role, "content": t.get("text", "")})
    msgs = normalize_dialogue(mapped)
    if msgs:
        conversations.append(msgs)
        dd_count += 1
print(f"  Added {dd_count} daily dialogues.")

# 3. henryhale/luganda-blended-skill-talk (4.8k chats)
print("3/6 Loading henryhale/luganda-blended-skill-talk...")
ds_bst = load_dataset("henryhale/luganda-blended-skill-talk", split="train")
bst_count = 0
for r in ds_bst:
    prev = safe_parse_list(r.get("previous_utterance"))
    free_m = safe_parse_list(r.get("free_messages"))
    guid_m = safe_parse_list(r.get("guided_messages"))
    turns = []
    for idx, u in enumerate(prev):
        turns.append({"role": "user" if idx % 2 == 0 else "assistant", "content": str(u)})
    for f_msg, g_msg in zip(free_m, guid_m):
        turns.append({"role": "user", "content": str(f_msg)})
        turns.append({"role": "assistant", "content": str(g_msg)})
    msgs = normalize_dialogue(turns)
    if msgs:
        conversations.append(msgs)
        bst_count += 1
print(f"  Added {bst_count} blended-skill chats.")

# 4. henryhale/tinychat-lug (sample 25k so it doesn't drown out richer dialogues)
print("4/6 Streaming henryhale/tinychat-lug (25k chats)...")
ds_tc = load_dataset("henryhale/tinychat-lug", split="train", streaming=True)
tc_count = 0
for r in ds_tc:
    msgs = normalize_dialogue(safe_parse_list(r.get("conversations")))
    if msgs:
        conversations.append(msgs)
        tc_count += 1
        if tc_count >= 50_000:
            break
print(f"  Added {tc_count} tinychat-lug chats.")

# 5. English Chat Replay (HuggingFaceTB/smoltalk -> everyday-conversations)
print("5/6 Loading English daily chat replay (HuggingFaceTB/smoltalk)...")
eng_count = 0
try:
    ds_eng = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
    for r in ds_eng:
        msgs = normalize_dialogue(r.get("messages", []))
        if msgs:
            conversations.append(msgs)
            eng_count += 1
    # Top up to ~15k with general smoltalk if needed
    if eng_count < 15_000:
        ds_eng2 = load_dataset("HuggingFaceTB/smoltalk", "default", split="train", streaming=True)
        for r in ds_eng2:
            msgs = normalize_dialogue(r.get("messages", []))
            if msgs and sum(len(m["content"]) for m in msgs) < 2500:
                conversations.append(msgs)
                eng_count += 1
                if eng_count >= 15_000:
                    break
except Exception as e:
    print(f"  Smoltalk fallback ({e})")
print(f"  Added {eng_count} English chat replay dialogues.")

# 6. Curated Day-to-Day Luglish (Code-Switching) Seed Conversations (upsampled 20x)
print("6/6 Adding Luglish code-switching conversational seeds...")
luglish_seeds = [
    [
        {"role": "user", "content": "Oli otya bro? Morning yo ebadde etya?"},
        {"role": "assistant", "content": "Ndi bulungi nnyo! Morning ebadde cool, just traffic ku Entebbe Road yeetuzizzaako katono. Ggwe ebintu bigenda bitya?"},
        {"role": "user", "content": "Nange ndi fine, just busy mu office leero."},
        {"role": "assistant", "content": "Kola mpola! Weebale kukola, ne bwe kiba kyetaagisa break funa aka-coffee oba caayi."},
    ],
    [
        {"role": "user", "content": "Network yange leero e-slow-inga nnyo, siyinza na ku-join-inga Zoom meeting."},
        {"role": "assistant", "content": "Awo kizibu! Gezaako okukyuusa ku 4G oba okwe-restart-inga router yo, oluusi kiyamba. Bwe kigaana, saba mukwano gwo akusindikire summary oba notes."},
    ],
    [
        {"role": "user", "content": "Nze nina ku-submit-inga report leero at 5pm naye ndi tired nnyo."},
        {"role": "assistant", "content": "Guma! Funa eddakiika 10 owummuleko oba onywe ku mazzi, oluvannyuma omalirize. Ekisinga obukulu kwe kutandika ne bwe kiba katono katono."},
    ],
    [
        {"role": "user", "content": "Hey, tu-meet-inge wa for lunch? Njagala rolex oba chips."},
        {"role": "assistant", "content": "Rolex ewooma nnyo! Tusobola okusisinkana ku Acacia oba mu town ku ssaawa musanvu. Let me know ekikwanguyira."},
    ],
    [
        {"role": "user", "content": "Enkuba etandise okutonnya ate siri na umbrella. Nkwate boda oba taxi?"},
        {"role": "assistant", "content": "Bwe kuba kutonnya nnyo, taxi esinga obukuumi n'okutabula mazzi. Boda mu nkuba oluusi eba nzibu era eyinza okuba ey'obulabe ku luguudo."},
    ],
    [
        {"role": "user", "content": "Can you help me write a short polite message in Luganda telling my boss nti ndi mulwadde leero?"},
        {"role": "assistant", "content": "Sure! Oyinza okugamba nti:\n\"Wasuze otya ssebo/nnyabo. Nkusaba okunsonyiwa, leero sisobola kujja ku mulimu kubanga mpulira obulwadde. Nja kukubuulira bwe nnaatereera. Weebale kutegeera.\""},
    ],
    [
        {"role": "user", "content": "Wasuze otya? Today feels so hot e Kampala."},
        {"role": "assistant", "content": "Wasuze otya naawe! Mazima omusana gwaka nnyo leero. Nywa amazzi mangi era bw'oba otambula fuba okutambula mu kisiikirize."},
    ],
    [
        {"role": "user", "content": "Battery y'essimu yange eweddeko, ate power teeri ku kitundu."},
        {"role": "assistant", "content": "Kiteeke ku Power Saving Mode oba Airplane Mode okukuuma obusobozi obusigaddewo, okutuusa amasannyalaze bwe ganadda."},
    ],
    [
        {"role": "user", "content": "Webale nnyo for helping me yesterday, you saved my day!"},
        {"role": "assistant", "content": "Tewali mutawaana! Ndi musanyufu okukuyamba. Anytime w'oba weetaaga obuyambi, mbuulira bw'oti."},
    ],
    [
        {"role": "user", "content": "Weekend eno ogenda wa? Any plans?"},
        {"role": "assistant", "content": "Sinnasalawo nnyo, naye ndowooza nja kubeera awaka nga mpummula era nga ndaba ku mupiira ne mikwano gyange. Ggwe olina plans ki?"},
    ],
]
for seed_chat in luglish_seeds:
    for _ in range(25):
        conversations.append(normalize_dialogue(seed_chat))

print(f"\nTotal SFT conversations before tokenization: {len(conversations)}")
random.shuffle(conversations)

def build_masked_sample(messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(input_ids) > args.max_len:
        input_ids = input_ids[:args.max_len]

    labels = [-100] * len(input_ids)
    i = 0
    n = len(input_ids)
    h_len = len(IM_START_ASST)
    while i < n:
        if i + h_len <= n and input_ids[i : i + h_len] == IM_START_ASST:
            i += h_len
            while i < n:
                labels[i] = input_ids[i]
                if input_ids[i] == IM_END:
                    i += 1
                    break
                i += 1
        else:
            i += 1

    # Drop examples whose assistant turns were completely truncated
    if all(l == -100 for l in labels):
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }

samples = []
for conv in conversations:
    item = build_masked_sample(conv)
    if item is not None:
        samples.append(item)

ds = Dataset.from_list(samples)

free("samples", "conversations", "ds_lima", "ds_dd", "ds_bst", "ds_tc", "ds_eng", "ds_eng2")

split_ds = ds.train_test_split(test_size=args.test_size, seed=args.seed)

print(f"Tokenized SFT train: {len(split_ds['train'])}, eval: {len(split_ds['test'])}")

split_ds.save_to_disk(args.out_dir)

print(f"Saved SFT dataset to {args.out_dir}")
