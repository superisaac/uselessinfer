#!/usr/bin/env python3
"""Time to first token (TTFT) of `uselessinfer serve` (or any OpenAI-compatible server) with a long shared system prompt.

For every repetition a fresh random system prompt of about --prefix-tokens tokens is built, so that nothing of it is in any
cache, and two streaming chat requests share it:

  A  the system prompt and a first question: nothing is cached, so its TTFT is the cost of computing the prompt
  B  the same system prompt and another question: with a prefix cache it only computes the question

--only a / --only b run just one of them with the same --seed, which is how the restart test goes: run `--only a`, restart
the server (with the same --kv-ssd-dir), run `--only b --seed <same>`: B then finds the prompt in the files.

Standard library only. Run it with `python3 -I tools/bench_server.py ...`.
"""
import argparse
import http.client
import json
import random
import statistics
import sys
import time
import urllib.parse

WORDS = ("amber basalt cinder dune ember fjord glacier harbor island juniper kelp lagoon meadow nebula orchard prairie quartz "
         "ridge summit tundra upland valley willow xenon yonder zephyr anchor beacon canyon delta estuary forest grove hollow").split()


def post(conn, body):
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    return conn.getresponse()


def ttft(url, system, question, max_tokens=1):
    """Seconds until the first streamed event, and the usage of the request."""
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "temperature": 0, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    resp = post(conn, body)
    if resp.status != 200:
        sys.exit(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    first = None
    prompt_tokens = None
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        if first is None:
            first = time.perf_counter() - t0
        data = line[6:]
        if data != "[DONE]":
            usage = json.loads(data).get("usage")
            if usage:
                prompt_tokens = usage["prompt_tokens"]
    conn.close()
    return first, prompt_tokens


def make_system(rng, n_words):
    return " ".join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(n_words))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--prefix-tokens", type=int, default=2048, help="size of the shared system prompt, in tokens (about)")
    ap.add_argument("-r", "--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", choices=["a", "b", "both"], default="both")
    args = ap.parse_args()

    # Words to tokens, from a probe that is not reused.
    probe = make_system(random.Random(999_999), 200)
    _, n = ttft(args.url, probe, "Hi", 1)
    per_word = (n - 30) / 200
    n_words = int(args.prefix_tokens / per_word)

    a_times, b_times, tokens = [], [], 0
    for rep in range(args.reps):
        system = make_system(random.Random(args.seed * 1000 + rep), n_words)
        if args.only in ("a", "both"):
            t, tokens = ttft(args.url, system, f"What is the first word? ({rep})")
            a_times.append(t)
        if args.only in ("b", "both"):
            t, tokens = ttft(args.url, system, f"What is the last word? ({rep})")
            b_times.append(t)
    print(f"prompt of {tokens} tokens ({n_words} words), {args.reps} repetitions")
    for name, ts in (("A (nothing cached)", a_times), ("B (same system prompt)", b_times)):
        if ts:
            print(f"  {name:<24} TTFT {statistics.mean(ts) * 1e3:9.1f} ms  (min {min(ts) * 1e3:.1f}, max {max(ts) * 1e3:.1f})")
    if a_times and b_times:
        a, b = statistics.mean(a_times), statistics.mean(b_times)
        print(f"  B is {100 * (1 - b / a):.1f}% faster than A")


if __name__ == "__main__":
    main()
