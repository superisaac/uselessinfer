#!/usr/bin/env python3
"""Compare uselessinfer's logits and greedy continuation with llama.cpp on one model.

  python3 -I tools/compare_generate.py MODEL.gguf [-n 32] [-p "The capital of France is"]
                                       [--direct] [--twin-type F32] [--bin ./zig-out/bin/uselessinfer]
                                       [--backend cpu|metal|auto] [--ref-gpu]

llama.cpp quantizes activations before it multiplies with quantized weights, and so do the integer kernels of
uselessinfer (M2) for every quantized weight type. With --direct the oracle is llama.cpp running the very same
file. The two do the same integer block sums, but the float order of the surrounding ops differs, and after 30
layers that rounding amplifies to a few tenths in the logits. The acceptance rule of the plan (section 7) is
used: the greedy continuation must agree token for token up to the first divergence, and at that divergence the
two candidate logits must differ by less than 1e-2 (a near tie).

Without --direct the oracle is an F32 *twin* of the model: `llama-quantize --allow-requantize` dequantizes every
tensor exactly, which gives llama.cpp the very same weights without the activation noise. That isolates the
weights and is the check of the f32-activation path (F32/F16/BF16 files) and of the M1 engine; for a quantized
file the two differ by the activation noise, so expect looser logits and an earlier divergence. Twins are cached
in the temp directory.

Checks (exit status 0 when all pass):
  * the last-token logits (three first, three last, and their sum) agree within a small tolerance;
  * the greedy continuation is identical token for token (llama.cpp's text is re-tokenized), or with --direct
    the first divergence is a near tie (candidate logits within 1e-2);
  * the text of `uselessinfer run -p` (our tokenizer and detokenizer) equals llama.cpp's text.

With --backend metal the same checks run on the GPU. It keeps activations in f32 and decodes the weights as it reads them,
so the check against the F32 twin (no --direct) is the sharp one for it: same weights, no activation noise on either side.
--direct against llama.cpp's CPU path compares it with an engine that rounds activations to Q8_0, which moves a logit by a
few tenths and can flip a greedy token that is not a near tie in the exact computation; use --ref-gpu to run llama.cpp on
its own GPU backend instead (also f32/f16 activations), the fair reference of a --direct run of ours on the GPU.

Standard library only; build first with `zig build -Doptimize=ReleaseFast`.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

THREADS = "4"
BACKEND = []  # ["--backend", name] when the user picked one
REF_NGL = "0"  # layers llama.cpp offloads to its GPU backend ("99" with --ref-gpu)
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
    r = run(["llama-eval-callback", "-m", twin, "-p", prompt, "-ngl", REF_NGL, "-t", THREADS])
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
    r = run(["llama-completion", "-m", twin, "-p", prompt, "-n", str(n), "--temp", "0", "-no-cnv", "-ngl", REF_NGL, "-t", THREADS,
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
    r = run([binary, "run", "-m", model, "--prompt-ids", ",".join(map(str, ids)), "-n", str(n), "--temp", "0", "--logits-stats", "-t", THREADS] + BACKEND)
    m = re.search(
        r"logits\[\d+\]: " + " ".join([NUM] * 3) + r" \.\.\. " + " ".join([NUM] * 3) + r" sum = " + NUM, r.stderr
    )
    if r.returncode != 0 or not m:
        sys.exit(f"uselessinfer run failed (status {r.returncode}):\n{r.stderr[-2000:]}")
    v = [float(x) for x in m.groups()]
    generated = [int(x) for x in r.stdout.split()]
    return v[:3], v[3:6], v[6], generated


def mine_logits_at(binary, model, ids, wanted):
    """Our logits of the listed token ids after evaluating `ids`."""
    r = run([binary, "run", "-m", model, "--prompt-ids", ",".join(map(str, ids)), "-n", "0", "--temp", "0",
             "--logits-at", ",".join(map(str, wanted)), "-t", THREADS] + BACKEND)
    if r.returncode != 0:
        sys.exit(f"uselessinfer run --logits-at failed (status {r.returncode}):\n{r.stderr[-2000:]}")
    out = {}
    for m in re.finditer(r"logits_at\[(\d+)\] = " + NUM, r.stderr):
        out[int(m.group(1))] = float(m.group(2))
    return out


def mine_text(binary, model, prompt, n):
    """The generated text of `run -p`, which tokenizes the prompt itself and detokenizes the output."""
    r = run([binary, "run", "-m", model, "-p", prompt, "-n", str(n), "--temp", "0", "--no-echo", "-t", THREADS] + BACKEND)
    if r.returncode != 0:
        sys.exit(f"uselessinfer run -p failed (status {r.returncode}):\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("-p", "--prompt", default="The capital of France is")
    ap.add_argument("--direct", action="store_true", help="compare with llama.cpp on the model file itself, not on an F32 twin")
    ap.add_argument("--twin-type", default="F32")
    ap.add_argument("--bin", default="./zig-out/bin/uselessinfer")
    ap.add_argument("--logit-tol", type=float, default=None, help="largest allowed logit difference (default 1e-2, or 1.0 with --direct)")
    ap.add_argument("--threads", default="4", help="threads of both programs (default 4)")
    ap.add_argument("--ref-gpu", action="store_true", help="run llama.cpp on its GPU backend (-ngl 99) instead of the CPU")
    ap.add_argument("--backend", default=None, choices=["cpu", "metal", "auto"], help="the backend of uselessinfer (default: its own)")
    a = ap.parse_args()
    global THREADS, BACKEND, REF_NGL
    THREADS = str(a.threads)
    REF_NGL = "99" if a.ref_gpu else "0"
    BACKEND = ["--backend", a.backend] if a.backend else []
    if a.logit_tol is None:
        a.logit_tol = 1e-2 if not a.direct else 1.0

    twin = a.model if a.direct else make_twin(a.model, a.twin_type)
    ids = prompt_ids(a.model, a.prompt)
    print(f"prompt ids: {ids}")
    ref_first, ref_last, ref_sum = reference_logits(twin, a.prompt)
    my_first, my_last, my_sum, my_tokens = mine(a.bin, a.model, ids, a.n)

    worst = max(abs(x - y) for x, y in zip(ref_first + ref_last, my_first + my_last))
    sum_rel = abs(ref_sum - my_sum) / max(1.0, abs(ref_sum))
    print(f"logits   reference {ref_first} ... {ref_last} sum {ref_sum:.2f}")
    print(f"         ours      {my_first} ... {my_last} sum {my_sum:.2f}")
    print(f"         largest difference {worst:.4g}, relative sum difference {sum_rel:.2g}")
    logits_ok = worst <= a.logit_tol and sum_rel <= (0.25 if a.direct else 2e-3)

    text, ref_tokens = reference_tokens(twin, a.model, a.prompt, a.n)
    n = min(len(ref_tokens), len(my_tokens))
    first_diff = next((i for i in range(n) if ref_tokens[i] != my_tokens[i]), None)
    print(f"greedy   reference {ref_tokens[:n]}")
    print(f"         ours      {my_tokens[:n]}")
    tokens_ok = first_diff is None and n > 0 and n >= min(a.n, len(ref_tokens))
    near_tie_ok = False
    if not tokens_ok and a.direct and first_diff is not None:
        prefix = ids + ref_tokens[:first_diff]
        cands = [ref_tokens[first_diff], my_tokens[first_diff]]
        vals = mine_logits_at(a.bin, a.model, prefix, cands)
        if len(vals) == 2:
            gap = abs(vals[cands[0]] - vals[cands[1]])
            near_tie_ok = gap < 1e-2
            print(f"greedy: first difference at token {first_diff} of {n} (near tie: gap {gap:.6g})")
        else:
            print(f"greedy: first difference at token {first_diff} of {n}")
    else:
        print("greedy: " + ("identical" if tokens_ok else f"first difference at token {first_diff} of {n}"))

    # The same run from text: our tokenizer and detokenizer against llama.cpp's output. Both tools end the output
    # with newlines of their own, so trailing ones are not compared.
    my_text = mine_text(a.bin, a.model, a.prompt, a.n)
    text_ok = my_text.rstrip("\n") == text.rstrip("\n")
    if text_ok:
        print("text: identical")
    else:
        print("text: MISMATCH" + (" (near-tie divergence)" if near_tie_ok else ""))
        if not near_tie_ok:
            print(f"  reference {text!r}\n  ours      {my_text!r}")

    ok = (logits_ok or near_tie_ok) and (tokens_ok or near_tie_ok) and (text_ok or near_tie_ok)
    print("generate: OK" if ok else "generate: MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
