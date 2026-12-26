"""Build llama.cpp, write a bilingual imatrix calibration text, and export F16/BF16 + all quantized GGUFs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BIN = "./llama.cpp/build/bin"

# Bilingual Luganda + English + Luglish calibration text for imatrix
CALIB_LINES = [
    "Oli otya munange? Leero obudde bulungi nnyo e Kampala. Nagenda mu katale okugula amatooke n'ebinyebwa.",
    "Bro, nina ku-submit-inga report leero ku makya naye internet yange e-slow-inga nnyo. Tu-meet-inge mu town.",
    "Wasuze otya, mukwano gwange? Ndi bulungi nnyo, weebale kumbuuza. Ggwe wasuze otya?",
    "Ssenteebe asimatuse okuttibwa abatamanyangamba bwebalumbye amakage mu kiro ekikeesezza olunaku olwa leero.",
    "Hey, how is your morning going? Let's grab a rolex and tea around lunch time if you finish early.",
    "Ettaka ly'okulimirako n'okulundirako ebiseera ebimu kisoomooza abalimi mu bitundu by'ebyalo.",
    "Translate this to Luganda: Good morning, I hope you have a great day at work today.",
    "Kino kitegeeza ki mu Lungereza: Webale nnyo olw'obuyambi bwo obw'amaanyi.",
    "Enkuba etandise okutonnya ate siri na umbrella. Nkwate boda oba taxi okutuuka awaka?",
    "Abayizi bangi basanyufu olw'okuyiga eby'emikono n'okukozesa kompyuta mu masomero gaabwe.",
] * 12  # ~120 paragraphs for stable activation statistics

# Standard, Legacy, and K-quant variants
STANDARD_QUANTS = [
    "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_1", "Q5_0", "Q4_K_M",
    "Q4_K_S", "Q4_1", "Q4_0", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K",
]

# I-quants (benefit heavily from --imatrix)
I_QUANTS = [
    "IQ4_NL", "IQ4_XS", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS",
    "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/kaggle/working/qwen25-0.5b-luganda-chat/final", help="trained Hugging Face model dir")
    p.add_argument("--work-dir", default="/kaggle/working", help="where llama.cpp, the calibration text and imatrix.dat go")
    p.add_argument("--out-dir", help="GGUF output dir (default: <work-dir>/gguf_exports)")
    p.add_argument("--name", default="luganda-qwen25-0.5b", help="GGUF file name prefix")
    p.add_argument("--quants", nargs="+", default=STANDARD_QUANTS + I_QUANTS, help="quant types to build")
    p.add_argument("--ctx", type=int, default=512, help="imatrix context size")
    p.add_argument("--chunks", type=int, default=40, help="imatrix chunks")
    p.add_argument("--threads", type=int, default=4, help="imatrix threads")
    p.add_argument("--build-jobs", type=int, default=4, help="parallel jobs for the llama.cpp build")
    return p.parse_args()


def run(*cmd):
    sys.stdout.flush()  # keep our progress lines in order with the tool output in notebooks
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    # Resolve before chdir so relative paths mean relative to where the script was started
    hf_dir = Path(args.model).resolve(strict=True)
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else work_dir / "gguf_exports"
    calib = work_dir / "imatrix_calib.txt"
    imatrix = str(work_dir / "imatrix.dat")
    f16_gguf = str(out_dir / f"{args.name}-F16.gguf")
    bf16_gguf = str(out_dir / f"{args.name}-BF16.gguf")

    os.chdir(work_dir)
    if not Path("llama.cpp").is_dir():
        run("git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git")

    run(sys.executable, "-m", "pip", "install", "-q", "-r", "llama.cpp/requirements.txt")

    # Compile llama.cpp tools (CPU build compiles cleanly in ~60s on Kaggle)
    run("cmake", "-S", "llama.cpp", "-B", "llama.cpp/build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF")
    run("cmake", "--build", "llama.cpp/build", "--config", "Release", "-j", str(args.build_jobs),
        "--target", "llama-quantize", "llama-imatrix", "llama-cli")

    calib.write_text("\n\n".join(CALIB_LINES), encoding="utf-8")
    print(f"Wrote {calib}")

    # convert_hf_to_gguf.py expects additional_special_tokens, newer transformers saves extra_special_tokens
    cfg_path = hf_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(cfg.get("extra_special_tokens"), list):
        cfg["additional_special_tokens"] = cfg.pop("extra_special_tokens")
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)

    print("1) Converting Hugging Face model -> F16 and BF16 GGUF...")
    run(sys.executable, "llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", f16_gguf, "--outtype", "f16")
    run(sys.executable, "llama.cpp/convert_hf_to_gguf.py", str(hf_dir), "--outfile", bf16_gguf, "--outtype", "bf16")

    print("2) Generating bilingual Importance Matrix (imatrix.dat)...")
    run(f"{BIN}/llama-imatrix", "-m", f16_gguf, "-f", str(calib), "-o", imatrix,
        "-c", str(args.ctx), "--chunks", str(args.chunks), "-t", str(args.threads))

    print("3) Quantizing across ALL GGUF variants...")
    for q in args.quants:
        out = str(out_dir / f"{args.name}-{q}.gguf")
        print(f"--- Building {q}{' (imatrix)' if q in I_QUANTS else ''} ---", flush=True)
        if subprocess.run([f"{BIN}/llama-quantize", "--imatrix", imatrix, f16_gguf, out, q]).returncode:
            print(f"Skipped {q}")

    print("4) Final GGUF Inventory:")
    for f in sorted(out_dir.glob("*.gguf")):
        print(f"{f.stat().st_size / 2**20:8.1f}M  {f}")


if __name__ == "__main__":
    main()
