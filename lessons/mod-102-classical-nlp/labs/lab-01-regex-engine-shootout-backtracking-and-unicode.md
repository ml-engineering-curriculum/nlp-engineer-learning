# Lab 01 · Regex Engine Shootout: Backtracking, Unicode, and RE2

**Duration:** ~45 minutes.
**Prerequisites:**

- Chapter [02](../02-regular-expressions-as-production-grammar.md).
- Python 3.10+.
- `pip install regex google-re2`. Stdlib `re` is already available.
- No network needed after install.

## Objective

See with your own eyes the three failure modes chapter 02 warns about:

1. **Catastrophic backtracking** in Python's stdlib `re`, and how RE2 removes it by construction.
2. **Unicode blindness** of stdlib `re`'s character classes vs. the third-party `regex` package's `\p{…}` property escapes and `\X` grapheme cluster.
3. **Normalisation sensitivity** — the same string in NFC vs. NFD matches different patterns until you normalise at the boundary.

Unlike [`exercise-01`](../exercises/exercise-01-regex-and-fst-normaliser.md) (which asks you to *build* a regex + FST normaliser with its own test tables), this lab is a guided observation session on patterns and inputs that already fail.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "regex>=2023.10" "google-re2>=1.1"
```

Create a working file `regex_shootout.py`:

```python
import re                 # stdlib
import regex              # third-party; supports \p{} and \X
import re2                # google-re2 wrapper; no backtracking
import time
import unicodedata
```

## Steps

### Step 1 — Catastrophic backtracking in stdlib `re` (chapter 02)

Write a small timer and run the canonical pathological pattern at increasing input lengths:

```python
def time_match(engine, pattern, text, label):
    t0 = time.perf_counter()
    try:
        engine.match(pattern, text)
        status = "match attempt completed"
    except Exception as e:
        status = f"error: {type(e).__name__}"
    dt = time.perf_counter() - t0
    print(f"  {label:18s} len={len(text):>4}  {dt*1000:>9.2f} ms  {status}")

PATTERN = r"^(a+)+$"
for n in (10, 20, 25, 28):                # keep the upper bound modest on stdlib re
    text = "a" * n + "b"
    print(f"\ninput: 'a'*{n} + 'b'")
    time_match(re,  PATTERN, text, "stdlib re")
    time_match(re2, PATTERN, text, "google-re2")
```

**Expected shape of the output (exact numbers depend on your CPU, but the scaling is what matters):**

- `stdlib re` times should grow *exponentially* in `n` — every extra `a` roughly doubles the wall-clock. On typical laptops, `n=25` is already in the hundreds of milliseconds to seconds; stop before `n=30` or your lab turns into a coffee break.
- `google-re2` times should be essentially flat — microseconds, regardless of `n`.

**Checkpoint:** you have just reproduced the pattern class chapter 02 names (`(…+)+`, `(…|…)*`, `.*[…]*`) and the mitigation it recommends first ("switch to RE2 / Rust `regex`"). Record one `n` where stdlib `re` exceeds 100 ms and the matching `re2` time at the same `n`; keep this pair as evidence for a later code review.

> **Do not** push stdlib `re` to `n=40` or higher without a wall-clock cap. Chapter 02 cites the Cloudflare July 2019 outage as the production case — the same pattern class brought down a WAF. The fix is the *engine*, not the input.

### Step 2 — Unicode character classes (chapter 02)

Stdlib `re`'s `\w`, `\d`, and `.` have known Unicode traps. The third-party `regex` package is the recommended fix because it supports Unicode property escapes and grapheme clusters.

```python
SAMPLES = [
    "English words 123",
    "Café naïve résumé",          # Latin with diacritics
    "Привет мир",                 # Cyrillic
    "日本語のテスト",               # Han + Kana (no whitespace between "words")
    "شكراً جزيلاً",                 # Arabic (RTL, with diacritics)
]

for s in SAMPLES:
    print(f"\ninput: {s!r}")
    # 1. stdlib re's \w with default flags (Python 3 default is re.UNICODE).
    tokens_re = re.findall(r"\w+", s)
    # 2. Unicode property escape via third-party `regex`:
    tokens_pL = regex.findall(r"\p{L}+", s)
    # 3. Grapheme clusters via third-party `regex`:
    graphemes = regex.findall(r"\X", s)
    print(f"  stdlib re  \\w+ : {tokens_re}")
    print(f"  regex     \\p{{L}}+: {tokens_pL}")
    print(f"  regex       \\X  : {graphemes[:12]}{' …' if len(graphemes)>12 else ''}")
```

**Expected shape:**

- Python 3's stdlib `re` is Unicode-aware by default, so `\w+` picks up `Café`, `Привет`, and `日本語` — but **not** combining marks in isolation, and it does *not* respect grapheme clusters.
- `\p{L}+` from the `regex` package gives the same word boundaries for Latin/Cyrillic/Han and makes the "any letter" intent explicit in code.
- `\X` iterates over **grapheme clusters** per UAX #29 — for an emoji ZWJ sequence this returns one match for the whole family, not five code points.

Add a quick emoji check:

```python
emoji = "I love 👨‍👩‍👧 breakfast"
print(f"\ninput: {emoji!r}")
print(f"  stdlib re  .  count : {len(re.findall(r'.', emoji))}")
print(f"  regex      \\X count : {len(regex.findall(r'\\X', emoji))}")
```

**Expected shape:** the two counts differ — stdlib `.` iterates code points (and may split a ZWJ sequence into five units), while `regex`'s `\X` groups the whole family emoji as one grapheme cluster. This is the practical consequence of chapter 02's "Match on grapheme clusters, not code points" rule.

**Checkpoint:** state in your own words, before Step 3, why a Unicode-blind regex counting "characters" would under- or over-report in a text with emoji, Arabic diacritics, and Hindi conjuncts.

### Step 3 — Normalisation sensitivity (chapters 02 + 04)

`é` can be a single code point (`U+00E9`, NFC) or two (`U+0065 U+0301`, NFD). A naïve regex will not match across both forms.

```python
NFC = "café"                                # U+00E9
NFD = unicodedata.normalize("NFD", NFC)     # U+0065 + U+0301
print(f"NFC: {NFC!r}  codepoints={[hex(ord(c)) for c in NFC]}")
print(f"NFD: {NFD!r}  codepoints={[hex(ord(c)) for c in NFD]}")

PAT = r"café"
print(f"\nmatching 'café' (NFC pattern) against:")
print(f"  NFC input: match={bool(re.search(PAT, NFC))}")
print(f"  NFD input: match={bool(re.search(PAT, NFD))}")

# Fix: normalise at the boundary.
print(f"\nafter NFC-normalising the input first:")
print(f"  NFD input (normalised): match={bool(re.search(PAT, unicodedata.normalize('NFC', NFD)))}")
```

**Expected shape:**

- The naïve `re.search(r'café', NFD_input)` returns `None` — the pattern is NFC, the input is NFD, and byte-for-byte they are not equal.
- After `unicodedata.normalize('NFC', input)` the match succeeds.

**Checkpoint:** chapter 02 says "Normalise before matching. `é` (NFC) and `é` (NFD, `e` + `U+0301`) do not match with a naïve regex. Apply NFC/NFKC at the pipeline boundary so the regex only ever sees one form." You have just reproduced that behaviour. Any front-door normaliser (chapter 04) must do this before any regex downstream sees the text.

### Step 4 — A smoke test for "patterns worth memorising" (chapter 02)

Chapter 02 lists six recurring patterns "with documented boundary conditions, not patterns that 'usually work'". Sanity-check two of them on positive and negative inputs:

```python
URL     = r'\bhttps?://[^\s<>"\']+'
IPV4    = r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b'

CASES = [
    (URL,  "visit https://example.com for info",        True),
    (URL,  "ping me at example.com",                    False),
    (IPV4, "IP is 10.0.0.1 here",                       True),
    (IPV4, "not an IP: 10.0.0.300",                     False),   # documented hole
    (IPV4, "localhost",                                 False),
]

for pat, text, expected in CASES:
    got = bool(re.search(pat, text))
    mark = "OK " if got == expected else "MISS"
    print(f"  [{mark}] expected={expected} got={got}  {text!r}")
```

**Expected shape:** all five rows should read `OK`. Chapter 02's IPv4 pattern enumerates the 0-255 ranges per octet, so `10.0.0.300` is correctly rejected; the chapter still flags residual holes (does not enforce no-leading-zeros, does not reject `0.0.0.0`). This is what the chapter means by "production grammar": patterns whose holes are known.

**Checkpoint:** pick either pattern, add three more positive and three more negative cases from your domain, and run them. If any case fails, you have learned a *new* boundary condition — document it in the same spirit as the chapter does.

## What to hand in

A short note (one page) containing:

1. The wall-clock pair from Step 1: one `n` where stdlib `re` exceeds 100 ms vs. `google-re2` at the same `n`.
2. One line per `regex` package feature you used (`\p{L}`, `\X`) with a sentence on when you would reach for it in production.
3. The NFC/NFD match pair from Step 3, with a one-sentence rule you now owe to every pipeline you write.
4. Your extended positive/negative table from Step 4, with any new boundary condition you discovered.

## Where to go next

- If Step 1 unsettled you, read Cloudflare's post-mortem referenced in chapter 02 and audit the regex surface in your current codebase for `(…+)+`, `(…|…)*`, and `.*[…]*` shapes.
- To graduate from pattern-chains to composable, invertible grammars, work through [`exercise-01`](../exercises/exercise-01-regex-and-fst-normaliser.md), which re-implements a semiotic class as a `pynini` FST.
- Chapter 04 builds the front-door normaliser that is responsible for the NFC/NFKC step you saw in Step 3.
