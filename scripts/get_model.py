import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://huggingface.co/karpathy/tinyllamas/resolve/main"
MODELS = {
    "stories260K": ("stories260K/stories260K.bin", "stories260K/tok512.bin"),
    "stories15M": ("stories15M.bin", None),
    "stories42M": ("stories42M.bin", None),
    "stories110M": ("stories110M.bin", None),
}
LLAMA2_TOK = "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"


def fetch(url, dest):
    if dest.exists():
        print(f"have {dest.name}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS, nargs="?", default="stories260K")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--offset", default="0x40000")
    args = ap.parse_args()

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    bin_path, tok_path = MODELS[args.model]
    ckpt = models / Path(bin_path).name
    fetch(f"{BASE}/{bin_path}", ckpt)
    if tok_path:
        tok = models / Path(tok_path).name
        fetch(f"{BASE}/{tok_path}", tok)
    else:
        tok = models / "tokenizer.bin"
        fetch(LLAMA2_TOK, tok)

    py = ROOT / ".venv" / "bin" / "python"
    if not py.exists():
        py = Path(sys.executable)
    mode = "fp32" if args.fp32 else "int8"
    img = models / f"{args.model}_{mode}.tllm"
    subprocess.run(
        [str(py), str(ROOT / "host" / "pack.py"), str(ckpt), str(img),
         "--tokenizer", str(tok)] + (["--fp32"] if args.fp32 else []),
        check=True,
    )
    uf2 = models / f"{args.model}_{mode}.uf2"
    subprocess.run(
        [str(py), str(ROOT / "scripts" / "make_uf2.py"), str(img), str(uf2),
         "--offset", args.offset],
        check=True,
    )
    print(f"flash with: python scripts/flash.py {uf2} build/firmware/llm/tllm.uf2")


if __name__ == "__main__":
    main()