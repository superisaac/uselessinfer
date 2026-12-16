#!/usr/bin/env python3
"""Compare uselessinfer with the llama.cpp tools installed on this machine (the reference oracle).

  compare_llama.py inspect  MODEL.gguf          metadata keys and tensor table vs `llama-gguf`
  compare_llama.py tokenize MODEL.gguf [N]      about N generated prompts vs `llama-tokenize`

Logits and greedy generation are compared by tools/compare_generate.py, which needs an F32 twin of the model.

Standard library only; run it as `python3 -I tools/compare_llama.py ...` from the repo root after
`zig build -Doptimize=ReleaseFast`.
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

BIN = "./zig-out/bin/uselessinfer"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", **kw)


def cmd_inspect(model):
    ref = run(["llama-gguf", model, "r"]).stdout
    ref_keys = re.findall(r"gguf_ex_read_0: kv\[\d+\]: key = (\S+)", ref)
    ref_tensors = {
        m[0]: (int(m[1]), int(m[2]), m[3])
        for m in re.findall(
            r"gguf_ex_read_1: tensor\[\d+\]: name = (\S+), size = (\d+), offset = (\d+), type = (\S+),", ref
        )
    }
    mine = run([BIN, "inspect", model]).stdout
    my_keys = re.findall(r"^  (\S+) = ", mine, re.M)
    my_tensors = {
        m[1]: (int(m[5]), int(m[4]), m[2])
        for m in re.findall(
            r"^  \[\s*(\d+)\] (\S+)\s+(\S+)\s+\[([^\]]*)\]\s+offset (\d+)\s+size (\d+)", mine, re.M
        )
    }
    # llama-gguf prints a key line per kv that it supports; compare as ordered subsequences.
    missing_keys = [k for k in ref_keys if k not in my_keys]
    bad = [n for n, v in ref_tensors.items() if my_tensors.get(n) != v]
    extra = [n for n in my_tensors if n not in ref_tensors]
    print(f"keys: reference {len(ref_keys)}, ours {len(my_keys)}, missing {len(missing_keys)}")
    print(f"tensors: reference {len(ref_tensors)}, ours {len(my_tensors)}, differing {len(bad)}, extra {len(extra)}")
    for n in bad[:5]:
        print("  differs:", n, "reference", ref_tensors[n], "ours", my_tensors.get(n))
    ok = ref_keys and ref_tensors and not missing_keys and not bad and not extra and len(ref_tensors) == len(my_tensors)
    print("inspect: OK" if ok else "inspect: MISMATCH")
    return 0 if ok else 1


# ---- tokenize -----------------------------------------------------------------------------------------

_WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an had "
          "they you were their one all we can her has there been if more when will would who so no what up out about "
          "into than them could other some time these two may then do first any my now such like our over man me even "
          "most made after also did many before must through back years where much your way well down should because "
          "each just those people how too little state good very make world still own see men work long get here "
          "between both life being under never day same another know while last might us great old year off come since "
          "against go came right used take three quixotic zephyr anthropomorphic sesquipedalian Mississippi "
          "onomatopoeia antidisestablishmentarianism naive resume cafe").split()
_PUNCT = ["!!!", "...", "?!?!", "<=>", "-->", "@#$%^&*()", "[]{}", "\\\\", "```", "~~~", "---", "***", "___", "==", "!=",
          "<<=", ">>>", "&&", "||", "::", ";;", "//", "/*", "*/", "#!", "$$", "%%", "^^", "+-", "-+", "()", "{}", "[]",
          "'", "''", "'''", '"', '""', "`", "``", "\\", "|", "_", "\u2014", "\u2013", "\u2026", "\u00ab\u00bb", "\u201c\u201d",
          "\u2018\u2019", "\u00bf?", "\u00a1!", "\u3001\u3002", "\uff0c\uff01", "\u2022", "\u00b7", "\u00a7", "\u00b6", "\u20ac$\u00a3\u00a5"]
_WS = [" ", "  ", "   ", "    ", "        ", "\t", "\t\t", "\n", "\n\n", "\n\n\n", "\r\n", "\r\n\r\n", "\r", "\x0b", "\x0c",
       "\u00a0", "\u0085", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003", "\u2004", "\u2005", "\u2006", "\u2007",
       "\u2008", "\u2009", "\u200a", "\u2028", "\u2029", "\u202f", "\u205f", "\u3000", " \n", "\n ", " \t", "\t ",
       "  \n  ", "\x1c", "\x1d", "\x1e", "\x1f", "\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u180e"]
_UNI = ["caf\u00e9 d\u00e9j\u00e0 vu na\u00efve Zo\u00eb \u00c5ngstr\u00f6m", "\u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5 \u039a\u03cc\u03c3\u03bc\u03b5",
        "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u041a\u0430\u043a \u0434\u0435\u043b\u0430?",
        "\u4f60\u597d\uff0c\u4e16\u754c\u3002\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff01",
        "\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\u3002\u3042\u308a\u304c\u3068\u3046", "\u30ab\u30bf\u30ab\u30ca \u3072\u3089\u304c\u306a \u6f22\u5b57",
        "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 123",
        "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e \u0915\u094d\u0937\u0924\u094d\u0930\u093f\u092f \u0915\u093f\u0924\u093e\u092c",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01", "\u01c5 \u01c8 \u01cb \u02b0 \u00aa \u00ba",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 family", "\U0001f44d\U0001f3fd thumbs",
        "\U0001f3f3\ufe0f\u200d\U0001f308 flag", "\U0001f1fa\U0001f1f8\U0001f1eb\U0001f1f7", "\U0001f600\U0001f603\U0001f604",
        "e\u0301 a\u0308 o\u0302 n\u0303", "\u2211 \u222b \u2202 \u2260 \u2264 \u221e \u221a \u03c0 \u2208 \u2200 \u2203",
        "\uff21\uff22\uff23\uff11\uff12\uff13 \uff58\uff59\uff5a",
        "x\u00b2 y\u00b3 \u00bd \u00bc \u2460 \u2469 \u216b \u0660\u0661\u0662\u0663 \u0966\u0967\u0968\u0969 \u0e51\u0e52\u0e53",
        "\u200b\u200c\u200d\ufeff\u2060", "\ue000 \uffff \ufffe \U0010ffff \u0378 \U000e0001", "\U0001d7ce\U0001d7cf mathematical digits",
        "\U0001d510\U0001d52b\U0001d526 \U0001d401\U0001d428\U0001d425\U0001d41d", "\u16a0\u16a2\u16a6 runic \U00010348 gothic",
        "\u2170\u2171\u2172", "\ufdfd", "\u02bbokina", "\ua7ff \u1e9e \u1c90 \u2c2f \u0870 \u0cf3 \U00011f00 \U0001e5d0"]
_CODE = ["def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n", '#include <stdio.h>\nint main(void) { printf("hi\\n"); return 0; }\n',
         '{"name": "Alice", "age": 30, "tags": ["a", "b"], "nested": {"x": 1.5e-3}}', "# Title\n\n* item one\n* item two\n\n```python\nprint('x')\n```\n",
         '<div class="a"><p>Hello &amp; goodbye</p></div>', "https://example.com/path/to/page?query=1&b=2#frag",
         "SELECT a, b FROM t WHERE x >= 10 AND y <> 'z' ORDER BY a DESC;", "/usr/local/bin/python3 -m pip install --upgrade pip",
         "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }", "const x = (a, b) => a ** b; // power", "\t\tif (x == 0) {\n\t\t\treturn;\n\t\t}\n",
         "1 + 2 * (3 - 4) / 5 % 6 == 7", "a@b.co, c.d@e-f.org", "$ ls -la | grep '^d' > out.txt 2>&1", "\\begin{equation} E = mc^2 \\end{equation}",
         "x = [i for i in range(10) if i % 2 == 0]", "    ", "class A:\n\n    def f(self):\n\n        pass\n\n\n", '<?xml version="1.0"?>\n<a b=\'c\'/>\n',
         "// TODO(fix): don't do this\n", "0x1F 0b1010 1e-9 3.14159 1,234,567.89 12:30:45 2024-01-31 (555) 123-4567 #ff00ff"]
_CONTRACTIONS = ["don't", "can't", "I'm", "you're", "they've", "she'll", "he'd", "it's", "that's", "we're", "isn't", "DON'T", "I'M", "YOU'RE",
                 "THEY'VE", "SHE'LL", "HE'D", "IT'S", "Don't", "He'S", "we'Re", "i'Ve", "o'clock", "rock 'n' roll", "'tis", "'", "''", "'s", "'S",
                 "s'", "'re", "'ll", "'d", "'m", "'t", "'ve", "x's's", "a'b'c", "ma'am", "y'all'd've", "\u2019s", "don\u2019t", "d'\u00e9j\u00e0", "l'\u00e9t\u00e9"]
_INVALID = [b"\x80", b"\xbf", b"\x80\x80\x80", b"\xc0\x80", b"\xc1\xbf", b"\xc2", b"\xe0\x80\x80", b"\xe0\x9f\xbf", b"\xe2\x82", b"\xed\xa0\x80",
            b"\xed\xbf\xbf", b"\xed\xa0\xbd\xed\xb8\x80", b"\xf0\x80\x80\x80", b"\xf0\x8f\xbf\xbf", b"\xf0\x9f\x98", b"\xf4\x90\x80\x80",
            b"\xf5\x80\x80\x80", b"\xf7\xbf\xbf\xbf", b"\xf8\x88\x80\x80\x80", b"\xfc\x84\x80\x80\x80\x80", b"\xfe", b"\xff", b"\xff\xfe",
            b"a\xffb", b"\xc3(", b"\xa0\xa1", b"\xe2(\xa1", b"\xe2\x82(", b"\xf0(\x8c\xbc", b"\xf0\x90(\xbc", b"\xf0(\x8c(", b"abc\x00def", b"\x00",
            b"\x00\x00\x00", b"\xef\xbf\xbd", b"\xef\xbf\xbd\xff", b"\xc3\xa9\xc3", b"\xe2\x82\xac\xe2\x82", b"\xf0\x9f\x98\x80\xf0\x9f\x98",
            b"hello \xf0\x9f", b"\xc3\xa9\xa9", b"\xe2\x82\xac\xac", b"\xf0\x9f\x98\x80\x80", b"1\xff2", b" \xff", b"\xff ", b"\n\xff\n", b"'\xff"]


def _rand_scalar(r):
    """A random Unicode scalar value, drawn from a random block."""
    blocks = [(0x20, 0x7e), (0xa0, 0x24f), (0x370, 0x3ff), (0x400, 0x4ff), (0x590, 0x6ff), (0x900, 0xdff), (0xe00, 0xeff), (0x1000, 0x10ff),
              (0x1e00, 0x1fff), (0x2000, 0x2bff), (0x3000, 0x30ff), (0x3400, 0x4dbf), (0x4e00, 0x9fff), (0xac00, 0xd7a3), (0xe000, 0xf8ff),
              (0xff00, 0xffef), (0x10000, 0x1007f), (0x1d400, 0x1d7ff), (0x1f300, 0x1faff), (0x20000, 0x2a6df), (0xe0000, 0xe007f), (0x0, 0x10ffff)]
    lo, hi = r.choice(blocks)
    while True:
        cp = r.randint(lo, hi)
        if not 0xd800 <= cp <= 0xdfff:
            return chr(cp)


def _sentence(r, lo=3, hi=40):
    words = [r.choice(_WORDS) for _ in range(r.randint(lo, hi))]
    if r.random() < 0.7:
        words[0] = words[0].capitalize()
    out = ""
    for w in words:
        out += (" " if out else "") + w + (r.choice([",", ";", ":", " -", "!", "?", "..."]) if r.random() < 0.12 else "")
    return out + r.choice([".", "!", "?", "", "...", ".\n", "\n\n"])


def _tok_cases(r, n, specials):
    """(category, bytes) pairs; deterministic for a given generator state."""
    sp = specials + ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<s>", "</s>", "<unk>", "<pad>"]
    out = []

    def add(cat, text):
        out.append((cat, text if isinstance(text, bytes) else text.encode("utf-8")))

    for s in ["", " ", "  ", "\n", "\t", "a", "A", "1", "!", "'", "\u00e9", "\u3000", "\r\n", "\x00"] + sp[:12]:
        add("empty/single", s)
    for k in [1000, 100000]:
        for unit in ["a", "ab", "Z", "1", "!", " ", "\n", "\u00e9", "\u4e2d", "\U0001f600", "a1", "'s", "-"]:
            if k == 100000 and unit not in ("a", "ab", "1", "!", " ", "\u00e9", "a1"):
                continue
            add("long", unit * (k // len(unit)))
    add("long", " " * 5000 + "x")
    add("long", "word " * 20000)
    add("long", "".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(100000)))
    add("long", "".join(r.choice(["a", "b", "ab", " ", "\n", "1", ",", "\u00e9"]) for _ in range(30000)))
    add("long", "\n" * 20000 + "end")
    for b in _INVALID:
        add("invalid-utf8", b)
    for _ in range(40):
        text = _sentence(r, 2, 12).encode()
        pos = r.randint(0, len(text))
        add("invalid-utf8", text[:pos] + r.choice(_INVALID) + text[pos:])
    for _ in range(150):
        add("invalid-utf8", bytes(r.randint(0, 255) for _ in range(r.randint(1, 24))))
    for s in sp:
        for t in [s, s + s, s * 5, "hello " + s, s + " hello", "hello" + s + "world", s + "\n", "\n" + s, "  " + s + "  ", s + s[:-1],
                  s[1:], s + ">", "a" + s + "b" + s + "c", s + "1234", "1234" + s, s + "\u00e9", "\u00e9" + s, s[:len(s) // 2] + s]:
            add("special", t)
    for _ in range(60):
        add("special", r.choice(sp) + r.choice(["", " ", "\n", "x", "  ", "1"]) + r.choice(sp))
    weights = [("prose", 18), ("contraction", 6), ("digits", 8), ("punct", 8), ("whitespace", 14), ("unicode", 14), ("randuni", 10),
               ("code", 8), ("fuzz", 14)]
    total = sum(w for _, w in weights)
    for cat, w in weights:
        for _ in range(max(1, n * w // total)):
            if cat == "prose":
                add(cat, _sentence(r, 1, 60))
            elif cat == "contraction":
                add(cat, " ".join(r.choice(_CONTRACTIONS + _WORDS) for _ in range(r.randint(1, 8))))
            elif cat == "digits":
                digits = "".join(r.choice("0123456789") for _ in range(r.randint(1, 20)))
                add(cat, r.choice(["", "x ", "No. ", "$", "#", "v", "\n", "- "]) + digits + r.choice(["", " ", ".", ",5", " apples", "px", "\n", "th"]))
            elif cat == "punct":
                add(cat, "".join(r.choice(_PUNCT + _WORDS + [" "]) for _ in range(r.randint(1, 10))))
            elif cat == "whitespace":
                add(cat, "".join(r.choice(_WS + _WORDS + _WORDS) for _ in range(r.randint(1, 8))))
            elif cat == "unicode":
                add(cat, r.choice(["", " ", "\n"]).join(r.choice(_UNI + _WORDS) for _ in range(r.randint(1, 4))))
            elif cat == "randuni":
                add(cat, "".join(_rand_scalar(r) for _ in range(r.randint(1, 16))))
            elif cat == "code":
                add(cat, "".join(r.choice(_CODE) for _ in range(r.randint(1, 3))))
            else:
                pool = _WORDS + _PUNCT + _WS + _UNI + _CODE + _CONTRACTIONS + sp
                add(cat, "".join(r.choice(pool) + r.choice(["", "", " ", "\n"]) for _ in range(r.randint(1, 30))))
    return out


def _tok_ref(model, data, flags, tmp, idx):
    """Ids from llama-tokenize for the raw bytes `data` (read with -f, so NUL and invalid UTF-8 are fine), or None."""
    path = os.path.join(tmp, f"case{idx}.bin")
    with open(path, "wb") as f:
        f.write(data)
    try:
        for _ in range(3):  # llama-tokenize occasionally dies when 8 of them start at once; a real failure repeats
            try:
                p = subprocess.run(["llama-tokenize", "-m", model, "--ids", "--log-disable", "--no-escape", *flags, "-f", path],
                                   capture_output=True, timeout=600)
            except subprocess.TimeoutExpired:
                continue
            lines = p.stdout.decode("utf-8", "replace").strip().splitlines()
            m = re.fullmatch(r"\[([-\d,\s]*)\]", lines[-1].strip()) if lines else None
            if p.returncode == 0 and m:
                return [int(x) for x in m.group(1).split(",") if x.strip()]
        return None
    finally:
        os.unlink(path)


def _tok_ours(model, cases, flags, tmp):
    """Ids from `uselessinfer tokenize` for each case: one --json call for the valid UTF-8 ones, -f for the rest."""
    ours = [None] * len(cases)
    strings, where = [], []
    for i, data in enumerate(cases):
        try:
            strings.append(data.decode("utf-8"))
            where.append(i)
        except UnicodeDecodeError:
            pass
    path = os.path.join(tmp, "cases.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strings, f, ensure_ascii=False)
    p = run([BIN, "tokenize", "-m", model, "--json", path, *flags])
    if p.returncode != 0:
        sys.exit(f"uselessinfer tokenize --json failed: {p.stderr.strip()[:500]}")
    for i, ids in zip(where, json.loads(p.stdout)):
        ours[i] = ids
    todo = [i for i, v in enumerate(ours) if v is None]

    def one(i):
        fp = os.path.join(tmp, f"ours{i}.bin")
        with open(fp, "wb") as f:
            f.write(cases[i])
        q = run([BIN, "tokenize", "-m", model, "-f", fp, *flags])
        os.unlink(fp)
        return json.loads(q.stdout) if q.returncode == 0 else None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, ids in zip(todo, pool.map(one, todo)):
            ours[i] = ids
    return ours


def _tok_show(data, limit=70):
    text = data.decode("utf-8", "backslashreplace").encode("unicode_escape").decode("ascii")
    return text if len(text) <= limit else f"{text[:limit]}... ({len(data)} bytes)"


def _tok_pass(model, cases, flags, tmp, title):
    """Compare ours with llama-tokenize on `cases`; print per-category results and return the mismatch count."""
    data = [c[1] for c in cases]
    with ThreadPoolExecutor(max_workers=8) as pool:
        refs = list(pool.map(lambda iv: _tok_ref(model, iv[1], flags, tmp, iv[0]), enumerate(data)))
    ours = _tok_ours(model, data, flags, tmp)
    stats, samples = {}, {}
    for (cat, d), ref, mine in zip(cases, refs, ours):
        ran, bad, noref = stats.get(cat, (0, 0, 0))
        if ref is None:
            stats[cat] = (ran, bad, noref + 1)
            print(f"  note: llama-tokenize failed three times on a {cat} case: {_tok_show(d)!r}")
            continue
        if ref != mine:
            bad += 1
            if len(samples.setdefault(cat, [])) < 3:
                at = next((k for k, (a, b) in enumerate(zip(ref, mine or [])) if a != b), min(len(ref), len(mine or [])))
                samples[cat].append((d, ref[max(0, at - 3):at + 5], (mine or [])[max(0, at - 3):at + 5], at, len(ref), len(mine or [])))
        stats[cat] = (ran + 1, bad, noref)
    print(f"-- {title}: {len(cases)} cases")
    for cat, (ran, bad, noref) in sorted(stats.items()):
        extra = f", reference failed on {noref}" if noref else ""
        print(f"  {cat:14s} ran {ran:5d}  mismatches {bad:4d}{extra}")
        for d, rw, mw, at, nr, nm in samples.get(cat, []):
            print(f"      {_tok_show(d)!r}\n        first difference at {at} (reference {nr} ids, ours {nm}): reference ...{rw} ours ...{mw}")
    return sum(b for _, b, _ in stats.values())


def cmd_tokenize(model, n="1200", seed="1234"):
    r = random.Random(int(seed))
    p = run([BIN, "tokenize", "-m", model, "--specials"])
    if p.returncode != 0:
        sys.exit(f"uselessinfer tokenize --specials failed: {p.stderr.strip()[:500]}")
    specials = [s for s in json.loads(p.stdout) if s.strip()]
    cases = _tok_cases(r, int(n), r.sample(specials, min(len(specials), 24)))
    sub = [c for c in cases if c[0] == "special"] + r.sample(cases, min(len(cases), 300))
    with tempfile.TemporaryDirectory() as tmp:
        bad = _tok_pass(model, cases, [], tmp, "default options (add_special, parse_special)")
        bad += _tok_pass(model, sub, ["--no-parse-special"], tmp, "--no-parse-special")
    print("tokenize: OK" if bad == 0 else f"tokenize: {bad} MISMATCHES")
    return 0 if bad == 0 else 1


COMMANDS = {"inspect": cmd_inspect, "tokenize": cmd_tokenize}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sys.exit(COMMANDS[sys.argv[1]](*sys.argv[2:]))
