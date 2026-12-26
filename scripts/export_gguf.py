"""Build llama.cpp, write a bilingual imatrix calibration text, and export F16/BF16 + all quantized GGUFs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from config import I_QUANTS, Config

C = Config()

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=f"{C.sft_output_dir}/final", help="trained Hugging Face model dir")
    p.add_argument("--work-dir", default=C.export_dir, help="where the calibration text and imatrix.dat go")
    p.add_argument("--out-dir", help="GGUF output dir (default: <work-dir>/gguf)")
    p.add_argument("--llama-cpp-dir", default=C.llama_cpp_dir, help="llama.cpp checkout and build, outside the exports")
    p.add_argument("--name", default=C.gguf_name, help="GGUF file name prefix")
    p.add_argument("--quants", nargs="+", default=C.gguf_quants, help="quant types to build")
    p.add_argument("--ctx", type=int, default=C.imatrix_ctx, help="imatrix context size")
    p.add_argument("--chunks", type=int, default=C.imatrix_chunks, help="imatrix chunks")
    p.add_argument("--threads", type=int, default=C.threads, help="imatrix threads")
    p.add_argument("--build-jobs", type=int, default=C.threads, help="parallel jobs for the llama.cpp build")
    return p.parse_args()


def run(*cmd):
    sys.stdout.flush()  # keep our progress lines in order with the tool output in notebooks
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    hf_dir = Path(args.model).resolve(strict=True)
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else work_dir / "gguf"
    calib = work_dir / "imatrix_calib.txt"
    imatrix = str(work_dir / "imatrix.dat")
    f16_gguf = str(out_dir / f"{args.name}-F16.gguf")
    bf16_gguf = str(out_dir / f"{args.name}-BF16.gguf")
    llama = Path(args.llama_cpp_dir).expanduser().resolve()
    bin_dir = llama / "build" / "bin"
    if any(d == llama or d in llama.parents for d in (work_dir, out_dir)):
        sys.exit(f"--llama-cpp-dir ({llama}) must be outside the exports ({work_dir}, {out_dir})")

    if not llama.is_dir():
        llama.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--depth", "1", C.llama_cpp_repo, str(llama))

    run(sys.executable, "-m", "pip", "install", "-q", "-r", str(llama / "requirements.txt"))

    # Compile llama.cpp tools
    run("cmake", "-S", str(llama), "-B", str(llama / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF")
    run("cmake", "--build", str(llama / "build"), "--config", "Release", "-j", str(args.build_jobs),
        "--target", "llama-quantize", "llama-imatrix", "llama-cli")

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    calib.write_text("\n\n".join(CALIB_LINES), encoding="utf-8")
    print(f"Wrote {calib}")

    # convert_hf_to_gguf.py expects additional_special_tokens, newer transformers saves extra_special_tokens
    cfg_path = hf_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(cfg.get("extra_special_tokens"), list):
        cfg["additional_special_tokens"] = cfg.pop("extra_special_tokens")
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    print("1) Converting Hugging Face model -> F16 and BF16 GGUF...")
    convert = str(llama / "convert_hf_to_gguf.py")
    run(sys.executable, convert, str(hf_dir), "--outfile", f16_gguf, "--outtype", "f16")
    run(sys.executable, convert, str(hf_dir), "--outfile", bf16_gguf, "--outtype", "bf16")

    print("2) Generating bilingual Importance Matrix (imatrix.dat)...")
    run(str(bin_dir / "llama-imatrix"), "-m", f16_gguf, "-f", str(calib), "-o", imatrix,
        "-c", str(args.ctx), "--chunks", str(args.chunks), "-t", str(args.threads))

    print("3) Quantizing across ALL GGUF variants...")
    for q in args.quants:
        out = str(out_dir / f"{args.name}-{q}.gguf")
        print(f"--- Building {q}{' (imatrix)' if q in I_QUANTS else ''} ---", flush=True)
        if subprocess.run([str(bin_dir / "llama-quantize"), "--imatrix", imatrix, f16_gguf, out, q]).returncode:
            print(f"Skipped {q}")

    print("4) Final GGUF Inventory:")
    for f in sorted(out_dir.glob("*.gguf")):
        print(f"{f.stat().st_size / 2**20:8.1f}M  {f}")


if __name__ == "__main__":
    main()
