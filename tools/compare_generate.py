#!/usr/bin/env python3
"""Compare uselessinfer's logits and greedy continuation with llama.cpp on one model.

  python3 -I tools/compare_generate.py MODEL.gguf [-n 32] [-p "The capital of France is"]
                                       [--twin-type F32] [--bin ./zig-out/bin/uselessinfer]

llama.cpp quantizes activations before it multiplies with quantized weights; uselessinfer (before
the integer kernels of M2) keeps activations in f32. So the oracle is an F32 *twin* of the model:
`llama-quantize --allow-requantize` dequantizes every tensor exactly, which gives llama.cpp the
very same weights without the activation noise. Twins are cached in the temp directory.

Checks (exit status 0 when all pass):
  * the last-token logits (three first, three last, and their sum) agree within a small tolerance;
  * the greedy continuation is identical token for token (llama.cpp's text is re-tokenized);
  * the text of `uselessinfer run -p` (our tokenizer and detokenizer) equals llama.cpp's text.

Standard library only; build first with `zig build -Doptimize=ReleaseFast`.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", **kw)


def make_twin(model, twin_type):
    cache = os.path.join(tempfile.gettempdir(), "uselessinfer-twins")
    os.makedirs(cache, exist_ok=True)
    twin = os.path.join(cache, os.path.basename(model) + f".{twin_type.lower()}.gguf")
    if os.path.exists(twin) and os.path.getmtime(twin) >= os.path.getmtime(model):
        return twin
    print(f"creating the {twin_type} twin {twin} ...", flush=True)
    r = run(["llama-quantize", "--allow-requantize", model, twin, twin_type])
    if r.returncode != 0:
        sys.exit(f"llama-quantize failed:\n{r.stderr[-2000:]}")
    return twin


def prompt_ids(model, prompt):
    r = run(["llama-tokenize", "-m", model, "--ids", "--log-disable", "-p", prompt])
    m = re.search(r"\[([\d,\s]*)\]", r.stdout)
    if not m:
        sys.exit(f"llama-tokenize gave no ids:\n{r.stdout}\n{r.stderr[-1000:]}")
    return [int(x) for x in m.group(1).split(",") if x.strip()]


def reference_logits(twin, prompt):
    r = run(["llama-eval-callback", "-m", twin, "-p", prompt, "-ngl", "0", "-t", "4"])
    out = r.stdout + r.stderr
    m = re.search(
        r"result_output = .*?\n\s*\[\s*\[\s*\[\s*" + r",\s*".join([NUM] * 3) + r",\s*\.\.\.,\s*" + r",\s*".join([NUM] * 3)
        + r"\s*\],.*?sum = " + NUM,
        out,
        re.S,
    )
    if not m:
        sys.exit("could not find result_output in llama-eval-callback's output")
    v = [float(x) for x in m.groups()]
    return v[:3], v[3:6], v[6]


def reference_tokens(twin, tokenizer_model, prompt, n):
    r = run(["llama-completion", "-m", twin, "-p", prompt, "-n", str(n), "--temp", "0", "-no-cnv", "-ngl", "0", "-t", "4",
             "--no-display-prompt"])
    text = r.stdout
    ids = prompt_ids_raw(tokenizer_model, text)
    return text, ids


def prompt_ids_raw(model, text):
    """Token ids of generated text: no BOS, nothing parsed as special."""
    r = run(["llama-tokenize", "-m", model, "--ids", "--log-disable", "--no-bos", "--no-parse-special", "-p", text])
    m = re.search(r"\[([\d,\s]*)\]", r.stdout)
    return [int(x) for x in m.group(1).split(",") if x.strip()] if m else []


def mine(binary, model, ids, n):
    r = run([binary, "run", "-m", model, "--prompt-ids", ",".join(map(str, ids)), "-n", str(n), "--temp", "0", "--logits-stats"])
    m = re.search(
        r"logits\[\d+\]: " + " ".join([NUM] * 3) + r" \.\.\. " + " ".join([NUM] * 3) + r" sum = " + NUM, r.stderr
    )
    if r.returncode != 0 or not m:
        sys.exit(f"uselessinfer run failed (status {r.returncode}):\n{r.stderr[-2000:]}")
    v = [float(x) for x in m.groups()]
    generated = [int(x) for x in r.stdout.split()]
    return v[:3], v[3:6], v[6], generated


def mine_text(binary, model, prompt, n):
    """The generated text of `run -p`, which tokenizes the prompt itself and detokenizes the output."""
    r = run([binary, "run", "-m", model, "-p", prompt, "-n", str(n), "--temp", "0", "--no-echo"])
    if r.returncode != 0:
        sys.exit(f"uselessinfer run -p failed (status {r.returncode}):\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("-p", "--prompt", default="The capital of France is")
    ap.add_argument("--twin-type", default="F32")
    ap.add_argument("--bin", default="./zig-out/bin/uselessinfer")
    ap.add_argument("--logit-tol", type=float, default=5e-3)
    a = ap.parse_args()

    twin = make_twin(a.model, a.twin_type)
    ids = prompt_ids(a.model, a.prompt)
    print(f"prompt ids: {ids}")
    ref_first, ref_last, ref_sum = reference_logits(twin, a.prompt)
    my_first, my_last, my_sum, my_tokens = mine(a.bin, a.model, ids, a.n)

    worst = max(abs(x - y) for x, y in zip(ref_first + ref_last, my_first + my_last))
    sum_rel = abs(ref_sum - my_sum) / max(1.0, abs(ref_sum))
    print(f"logits   reference {ref_first} ... {ref_last} sum {ref_sum:.2f}")
    print(f"         ours      {my_first} ... {my_last} sum {my_sum:.2f}")
    print(f"         largest difference {worst:.4g}, relative sum difference {sum_rel:.2g}")
    logits_ok = worst <= a.logit_tol and sum_rel <= 2e-3

    text, ref_tokens = reference_tokens(twin, a.model, a.prompt, a.n)
    n = min(len(ref_tokens), len(my_tokens))
    first_diff = next((i for i in range(n) if ref_tokens[i] != my_tokens[i]), None)
    print(f"greedy   reference {ref_tokens[:n]}")
    print(f"         ours      {my_tokens[:n]}")
    tokens_ok = first_diff is None and n > 0 and n >= min(a.n, len(ref_tokens))
    print("greedy: " + ("identical" if tokens_ok else f"first difference at token {first_diff} of {n}"))

    # The same run from text: our tokenizer and detokenizer against llama.cpp's output. Both tools end the output
    # with newlines of their own, so trailing ones are not compared.
    my_text = mine_text(a.bin, a.model, a.prompt, a.n)
    text_ok = my_text.rstrip("\n") == text.rstrip("\n")
    if text_ok:
        print("text: identical")
    else:
        print(f"text: MISMATCH\n  reference {text!r}\n  ours      {my_text!r}")

    ok = logits_ok and tokens_ok and text_ok
    print("generate: OK" if ok else "generate: MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
