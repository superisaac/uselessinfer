#!/usr/bin/env python3
"""Generate src/tokenizer/unicode_tables.zig: the code point classes the pre-tokenizers need.

  python3 -I tools/gen_unicode.py            # rewrite src/tokenizer/unicode_tables.zig
  python3 -I tools/gen_unicode.py --check    # exit 1 when the committed file is out of date
  python3 -I tools/gen_unicode.py --compare unicode-data.cpp
                                             # exit 1 unless the classes equal those in a local copy of
                                             # llama.cpp's src/unicode-data.cpp (read, never copied)

Three classes are emitted as sorted range tables with a binary-search lookup:

  letter  \\p{L}         general categories Lu Ll Lt Lm Lo
  number  \\p{N}         general categories Nd Nl No
  space   White_Space    the 25 code points listed below (NOT Python's str.isspace, which also
                         accepts U+001C..U+001F)

Everything else (controls, marks, punctuation, symbols, unassigned) is "other" for the tokenizer.
The Unicode version is whatever this interpreter's `unicodedata` ships (16.0.0 at the time of writing);
it is written into the header of the generated file. Standard library only.

llama.cpp's tables stop before Unicode 16.0. The 4302 letters and 80 digits that 16.0 added (see the two
lists below) are left out so that pre-tokenization, and therefore the ids, match `llama-tokenize`; `--compare`
proves that nothing else differs. Empty the lists to follow Unicode 16.0 once llama.cpp catches up.
"""
import re
import sys
import unicodedata
from pathlib import Path

MAX_CP = 0x110000
OUT = Path(__file__).resolve().parent.parent / "src" / "tokenizer" / "unicode_tables.zig"

WHITE_SPACE = [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
assert len(WHITE_SPACE) == 25

# Letters / decimal digits that Unicode 16.0 added and llama.cpp's tables still call "unassigned".
NOT_YET_LETTERS = [
    (0x1C89, 0x1C8A), (0xA7CB, 0xA7CD), (0xA7DA, 0xA7DC), (0x105C0, 0x105F3), (0x10D4A, 0x10D65), (0x10D6F, 0x10D85),
    (0x10EC2, 0x10EC4), (0x11380, 0x11389), (0x1138B, 0x1138B), (0x1138E, 0x1138E), (0x11390, 0x113B5),
    (0x113B7, 0x113B7), (0x113D1, 0x113D1), (0x113D3, 0x113D3), (0x11BC0, 0x11BE0), (0x13460, 0x143FA),
    (0x16100, 0x1611D), (0x16D40, 0x16D6C), (0x18CFF, 0x18CFF), (0x1E5D0, 0x1E5ED), (0x1E5F0, 0x1E5F0),
]
NOT_YET_NUMBERS = [
    (0x10D40, 0x10D49), (0x116D0, 0x116E3), (0x11BF0, 0x11BF9), (0x16130, 0x16139), (0x16D70, 0x16D79),
    (0x1CCF0, 0x1CCF9), (0x1E5F1, 0x1E5FA),
]

# Code points the generated spot-check test compares against `unicodedata` (boundaries, odd categories).
SAMPLES = [
    0x00, 0x09, 0x0A, 0x0D, 0x1C, 0x1F, 0x20, 0x21, 0x2F, 0x30, 0x39, 0x3A, 0x40, 0x41, 0x5A, 0x5B, 0x60, 0x61,
    0x7A, 0x7B, 0x7F, 0x85, 0xA0, 0xAA, 0xAD, 0xB2, 0xB5, 0xBA, 0xBC, 0xD7, 0xDF, 0xF7, 0x2B0, 0x300, 0x370,
    0x3A3, 0x410, 0x5D0, 0x627, 0x660, 0x966, 0x93E, 0xE01, 0x1680, 0x1FFF, 0x2000, 0x200A, 0x200B, 0x200D,
    0x2028, 0x202F, 0x205F, 0x2160, 0x2460, 0x2764, 0x3000, 0x3007, 0x3042, 0x30A2, 0x4E00, 0x9FFF, 0xAC00,
    0xD7A3, 0xD800, 0xE000, 0xFF10, 0xFF21, 0xFFFD, 0x10000, 0x1D7CE, 0x1F3FB, 0x1F600, 0x20000, 0x2A6DF,
    0xE0001, 0x10FFFF,
    0x1C88, 0x1C89, 0x1C8A, 0x1C8B, 0x13460, 0x143FA, 0x10D40, 0x10D49, 0x1E5F1, 0x1CCF0, # Unicode 16.0 additions, left out
]


def to_ranges(cps):
    """Collapse sorted code points into inclusive [lo, hi] ranges."""
    out = []
    for cp in cps:
        if out and out[-1][1] + 1 == cp:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def held_back(cp, ranges):
    return any(lo <= cp <= hi for lo, hi in ranges)


def is_letter(cp):
    return unicodedata.category(chr(cp)).startswith("L") and not held_back(cp, NOT_YET_LETTERS)


def is_number(cp):
    return unicodedata.category(chr(cp)).startswith("N") and not held_back(cp, NOT_YET_NUMBERS)


def by_class(pred):
    return to_ranges(cp for cp in range(MAX_CP) if pred(cp))


def table(name, ranges, cols=8):
    """Eight values per row, column-aligned exactly the way `zig fmt` aligns them (so the file is fmt-stable)."""
    flat = [v for r in ranges for v in r]
    rows = [[f"0x{v:X}," for v in flat[i : i + cols]] for i in range(0, len(flat), cols)]
    widths = [max(len(row[j]) for row in rows if j < len(row)) for j in range(cols)]
    lines = [f"const {name} = [_]u32{{"]
    for row in rows:
        lines.append("    " + " ".join(c.ljust(widths[j]) for j, c in enumerate(row)).rstrip())
    lines.append("};")
    return "\n".join(lines)


def count(ranges):
    return sum(hi - lo + 1 for lo, hi in ranges)


def render():
    letter, number, space = by_class(is_letter), by_class(is_number), to_ranges(sorted(WHITE_SPACE))
    checks = []
    for cp in SAMPLES:
        cat = unicodedata.category(chr(cp))
        flags = (is_letter(cp), is_number(cp), cp in WHITE_SPACE)
        checks.append(f"    try expectClass(0x{cp:X}, {', '.join(str(f).lower() for f in flags)}); // {cat}")
    return f"""//! GENERATED by tools/gen_unicode.py (Unicode {unicodedata.unidata_version}, from Python's unicodedata). Do not edit.
//! Regenerate with `python3 -I tools/gen_unicode.py`.
//!
//!   letter  \\p{{L}}       categories Lu Ll Lt Lm Lo   {len(letter)} ranges, {count(letter)} code points
//!   number  \\p{{N}}       categories Nd Nl No         {len(number)} ranges, {count(number)} code points
//!   space   White_Space   25 code points             {len(space)} ranges
//!
//! The {count(NOT_YET_LETTERS)} letters and {count(NOT_YET_NUMBERS)} digits that Unicode 16.0 added are left out, matching llama.cpp's tables.
//!
//! Anything not listed (controls, marks, punctuation, symbols, unassigned) is "other".
const std = @import("std");

/// Sorted, disjoint, non-adjacent inclusive ranges, stored as flat (lo, hi) pairs.
{table("letter", letter)}

{table("number", number)}

{table("space", space)}

fn inRanges(t: []const u32, cp: u32) bool {{
    var lo: usize = 0;
    var hi: usize = t.len / 2;
    while (lo < hi) {{
        const mid = lo + (hi - lo) / 2;
        if (cp < t[2 * mid]) {{
            hi = mid;
        }} else if (cp > t[2 * mid + 1]) {{
            lo = mid + 1;
        }} else {{
            return true;
        }}
    }}
    return false;
}}

/// `\\p{{L}}`
pub fn isLetter(cp: u32) bool {{
    if (cp < 0x80) return std.ascii.isAlphabetic(@intCast(cp));
    return inRanges(&letter, cp);
}}

/// `\\p{{N}}`
pub fn isNumber(cp: u32) bool {{
    if (cp < 0x80) return std.ascii.isDigit(@intCast(cp));
    return inRanges(&number, cp);
}}

/// `\\s` as llama.cpp defines it: the White_Space property.
pub fn isSpace(cp: u32) bool {{
    return inRanges(&space, cp);
}}

fn expectClass(cp: u32, l: bool, n: bool, s: bool) !void {{
    try std.testing.expectEqual(l, isLetter(cp));
    try std.testing.expectEqual(n, isNumber(cp));
    try std.testing.expectEqual(s, isSpace(cp));
}}

fn expectWellFormed(t: []const u32) !void {{
    try std.testing.expect(t.len % 2 == 0);
    var prev_hi: ?u32 = null;
    var i: usize = 0;
    while (i < t.len) : (i += 2) {{
        try std.testing.expect(t[i] <= t[i + 1] and t[i + 1] < 0x110000);
        if (prev_hi) |p| try std.testing.expect(t[i] > p + 1);
        prev_hi = t[i + 1];
    }}
}}

fn countCodePoints(t: []const u32) u32 {{
    var n: u32 = 0;
    var i: usize = 0;
    while (i < t.len) : (i += 2) n += t[i + 1] - t[i] + 1;
    return n;
}}

test "tables are sorted, disjoint and not adjacent" {{
    try expectWellFormed(&letter);
    try expectWellFormed(&number);
    try expectWellFormed(&space);
}}

test "tables have the generated sizes" {{
    try std.testing.expectEqual(@as(u32, {count(letter)}), countCodePoints(&letter));
    try std.testing.expectEqual(@as(u32, {count(number)}), countCodePoints(&number));
    try std.testing.expectEqual(@as(u32, 25), countCodePoints(&space));
}}

test "spot checks against unicodedata" {{
{chr(10).join(checks)}
}}
"""


def compare(path):
    """Exit status 0 iff our classes equal those of llama.cpp's table in `path` (its src/unicode-data.cpp)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    block = re.search(r"unicode_ranges_flags = \{[^\n]*\n(.*?)\n\};", text, re.S).group(1)
    entries = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", block)]
    ws = {int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+)", re.search(r"unicode_set_whitespace = \{(.*?)\};", text, re.S).group(1))}
    flags = [1] * MAX_CP  # 1 = undefined; an entry holds from its start to the next entry's start - 1
    for (start, f), (nxt, _) in zip(entries, entries[1:]):
        end = min(nxt, MAX_CP)
        flags[start:end] = [f] * (end - start)
    letters = [cp for cp in range(MAX_CP) if bool(flags[cp] & 0x4) != is_letter(cp)]
    numbers = [cp for cp in range(MAX_CP) if bool(flags[cp] & 0x2) != is_number(cp)]
    print(f"white space: {'equal' if ws == set(WHITE_SPACE) else 'DIFFERENT'} ({len(ws)} code points)")
    print(f"letters: {len(letters)} code points differ; numbers: {len(numbers)} differ (of {MAX_CP})")
    for name, cps in (("letters", letters), ("numbers", numbers)):
        for lo, hi in to_ranges(cps)[:10]:
            print(f"  {name} U+{lo:04X}..U+{hi:04X} (python: {unicodedata.category(chr(lo))}, llama.cpp flags 0x{flags[lo]:04X})")
    return 0 if ws == set(WHITE_SPACE) and not letters and not numbers else 1


def main():
    if "--compare" in sys.argv[1:]:
        return compare(sys.argv[sys.argv.index("--compare") + 1])
    text = render()
    if "--check" in sys.argv[1:]:
        ok = OUT.exists() and OUT.read_text() == text
        print("unicode_tables.zig is up to date" if ok else "unicode_tables.zig is out of date")
        return 0 if ok else 1
    OUT.write_text(text)
    print(f"wrote {OUT} (Unicode {unicodedata.unidata_version})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
