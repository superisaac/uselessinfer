#!/usr/bin/env python3
"""Speed of speculative decoding (prompt lookup) in `uselessinfer run`, on a few kinds of text.

For every workload the same request is run with and without `--spec-draft N`, interleaved, `--reps` times each, and the
median time of the whole request (time to the first token plus generation: the time the user waits) is compared. The
printed text must be the same with and without drafts, sampled requests included (the seed is fixed): on the CPU it is, bit
for bit; on the GPU a near tie may differ, which the script reports. Model loading is not counted: the times are the ones
`run` prints.

    python3 -I tools/bench_spec.py -m MODEL.gguf --backend cpu --reps 5 --draft 4,8

Standard library only.
"""
import argparse
import re
import statistics
import subprocess
import sys

PASSAGE = (
    "The old lighthouse stood at the end of a long, narrow spit of land, where the sea met the sky in a grey line. Every evening "
    "the keeper climbed the two hundred and twelve steps to the lamp room, wound the clockwork, and lit the great lamp. Ships "
    "passing in the night saw its beam sweep across the water, once every ten seconds, and steered by it. In winter the storms "
    "came early, and the spray reached the windows of the lamp room. The keeper wrote the weather in his log each morning, and "
    "each morning the log began the same way: the wind, the tide, the number of ships he had seen."
)

WORKLOADS = {
    "copy": "Repeat the following text exactly, word for word, and add nothing else.\n\n" + PASSAGE,
    "json": "Write a JSON array of 12 objects, each with the fields id, name, email and city. Output only the JSON.",
    "count": "Count from 1 to 60, one number per line, writing the word item before each number.",
    "code": "Write a Python class Stack with push, pop, peek and is_empty methods, each with a docstring.",
    "chat": "Explain in detail why the sky is blue and why sunsets are red.",
}

PROMPT = re.compile(r"prompt: (\d+) tokens in ([\d.]+) ms")
GENERATION = re.compile(r"generation: (\d+) tokens in ([\d.]+) ms")
SPECULATION = re.compile(r"speculation: (\d+) tokens drafted in (\d+) steps, (\d+) confirmed")


def run_once(binary, model, backend, prompt, n, temp, extra):
    cmd = [binary, "run", "-m", model, "--chat", "--temp", temp, "--seed", "1", "--no-echo", "-n", str(n), "--backend", backend, "-p", prompt] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{' '.join(cmd[:4])} ... failed:\n{p.stderr[-800:]}")
    pm = PROMPT.search(p.stderr)
    gm = GENERATION.search(p.stderr)
    if not pm or not gm:
        sys.exit("cannot read the timings of `run`:\n" + p.stderr[-800:])
    sm = SPECULATION.search(p.stderr)
    return {
        "text": p.stdout,
        "ms": float(pm.group(2)) + float(gm.group(2)),
        "tokens": int(gm.group(1)) + 1,
        "drafted": int(sm.group(1)) if sm else 0,
        "steps": int(sm.group(2)) if sm else 0,
        "accepted": int(sm.group(3)) if sm else 0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--binary", default="zig-out/bin/uselessinfer")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("-n", type=int, default=200, help="tokens to generate at most")
    ap.add_argument("--temp", default="0", help="sampling temperature (0: greedy)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--draft", default="4,8", help="comma separated --spec-draft values to compare with no drafts")
    ap.add_argument("--workloads", default=",".join(WORKLOADS), help="comma separated subset of: " + ", ".join(WORKLOADS))
    ap.add_argument("--extra", default="", help="more options for `run`, as one string (e.g. '--spec-ngram-min 3')")
    args = ap.parse_args()
    extra = args.extra.split()
    configs = [("plain", [])] + [(f"draft {k}", ["--spec-draft", k] + extra) for k in args.draft.split(",")]

    print(f"{args.model.rsplit('/', 1)[-1]}, backend {args.backend}, temperature {args.temp}, up to {args.n} tokens, median of {args.reps}")
    print(f"{'workload':<8} {'config':<9} {'tokens':>6} {'ms':>8} {'tok/s':>7} {'speedup':>8} {'confirmed':>10} {'tok/step':>9}  text")
    for name in args.workloads.split(","):
        prompt = WORKLOADS[name]
        runs = {c: [] for c, _ in configs}
        for _ in range(args.reps):
            for c, opts in configs:
                runs[c].append(run_once(args.binary, args.model, args.backend, prompt, args.n, args.temp, opts))
        base_ms = statistics.median(r["ms"] for r in runs["plain"])
        base_text = runs["plain"][0]["text"]
        for c, _ in configs:
            rs = runs[c]
            ms = statistics.median(r["ms"] for r in rs)
            tokens = rs[0]["tokens"]
            drafted = sum(r["drafted"] for r in rs)
            accepted = sum(r["accepted"] for r in rs)
            steps = sum(r["steps"] for r in rs)
            conf = f"{100 * accepted / drafted:.0f}%" if drafted else "-"
            per_step = f"{(steps + accepted) / steps:.2f}" if steps else "-"
            same = "same" if all(r["text"] == base_text for r in rs) else "DIFFERENT"
            print(f"{name:<8} {c:<9} {tokens:>6} {ms:>8.1f} {1000 * tokens / ms:>7.1f} {base_ms / ms:>7.2f}x {conf:>10} {per_step:>9}  {same}")


if __name__ == "__main__":
    main()
