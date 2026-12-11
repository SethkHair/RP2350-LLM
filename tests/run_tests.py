import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))

from model import load_checkpoint
from pack import pack
from reference import Ref

BUILD = ROOT / "build" / "tests"
PY = sys.executable


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"failed: {cmd}")
    return r.stdout.strip()


def main():
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "models" / "stories260K.bin")
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    prompt = [1]
    BUILD.mkdir(parents=True, exist_ok=True)
    cfg, w = load_checkpoint(checkpoint)

    exe = BUILD / "host_test"
    run([
        "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-DTLLM_HOST=1",
        "-I", str(ROOT / "firmware" / "llm"),
        str(ROOT / "tests" / "host_test.c"), str(ROOT / "firmware" / "llm" / "core.c"),
        "-lm", "-o", str(exe),
    ])

    failures = 0
    for mode in ("fp32", "int8", "q4"):
        img_path = BUILD / f"model_{mode}.tllm"
        img_path.write_bytes(
            pack(cfg, w, int8=(mode == "int8"), q4=(mode == "q4"))
        )
        ref = Ref(cfg, w, int8=(mode != "fp32"), q4=(mode == "q4"))
        expected = ref.generate(prompt, steps)
        for variant in ([], ["argmax"], ["sd"], ["pre"]):
            label = mode + ("+" + variant[0] if variant else "")
            got = run([str(exe), str(img_path), str(steps), ",".join(map(str, prompt))] + variant)
            got_tokens = [int(t) for t in got.split(",")]
            if got_tokens == expected:
                print(f"{label}: PASS ({steps} tokens, image {img_path.stat().st_size} bytes)")
            else:
                failures += 1
                n = min(len(got_tokens), len(expected))
                first = next((i for i in range(n) if got_tokens[i] != expected[i]), n)
                print(f"{label}: FAIL at token {first}: C={got_tokens[first:first+5]} ref={expected[first:first+5]}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()