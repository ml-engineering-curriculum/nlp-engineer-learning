# Lab 01 · Tokenizer Safari: Comparing Pretrained Tokenizers Across Scripts and Domains

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapters [01](../01-why-tokenization-shapes-every-later-decision.md), [02](../02-byte-pair-encoding-and-byte-level-bpe.md), [03](../03-wordpiece-and-unigram-language-model.md), [04](../04-sentencepiece-and-language-family-selection.md), and [05](../05-unicode-correct-text-processing.md).
- Python 3.10+.
- `pip install transformers tokenizers sentencepiece` (no model weights are needed for this lab — tokenizer files only).
- Internet access to download tokenizer files from the Hugging Face Hub, or pre-cached `~/.cache/huggingface/` entries for `gpt2`, `bert-base-uncased`, and `t5-small`.

## Objective

See with your own eyes how BPE (byte-level), WordPiece, and Unigram LM behave on the same input. By the end of the lab you should be able to:

- Load three pretrained tokenizers and encode the same string with each.
- Point at the output differences and explain *why* each occurred, grounded in chapters 02-04.
- Report fertility for English, Japanese, and code snippets across the three tokenizers.
- Demonstrate a leading-space bug in byte-level BPE and the `[UNK]` failure mode in WordPiece.

Unlike [`exercise-01`](../exercises/exercise-01-bpe-from-scratch-and-against-hf-tokenizers.md) (which asks you to *implement* BPE) and [`exercise-02`](../exercises/exercise-02-sentencepiece-unigram-vs-wordpiece-experiment.md) (which asks you to *train* new tokenizers and compare), this lab is a guided observation of pretrained tokenizers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "transformers>=4.40" "tokenizers>=0.15" "sentencepiece>=0.2"
```

Create a working file `safari.py`:

```python
from transformers import AutoTokenizer

TOKENIZERS = {
    "gpt2 (byte-level BPE)":    AutoTokenizer.from_pretrained("gpt2"),
    "bert-base (WordPiece)":    AutoTokenizer.from_pretrained("bert-base-uncased"),
    "t5-small (SP Unigram)":    AutoTokenizer.from_pretrained("t5-small"),
}

def show(label, text):
    print(f"\n=== {label} ===")
    print(f"input: {text!r}")
    for name, tok in TOKENIZERS.items():
        ids = tok.encode(text, add_special_tokens=False)
        pieces = tok.convert_ids_to_tokens(ids)
        print(f"  {name:28s} len={len(ids):3d}  {pieces}")
```

## Steps

### Step 1 — Plain English, no surprises (chapter 01-02)

```python
show("English, plain", "The quick brown fox jumps over the lazy dog.")
```

**Expected shape of the output (the exact token strings may differ by tokenizer version):**

- GPT-2: ~10 tokens; every word after the first begins with `Ġ` (printable image of a leading space).
- BERT: ~10 tokens; everything is lower-case (uncased variant); the final `.` is its own token; continuation pieces, when they appear, are prefixed with `##`.
- T5: ~10 tokens; every word-initial token begins with `▁`; punctuation is its own piece.

**Checkpoint:** you should be able to point at *three different ways* the three tokenizers encode "whitespace between words" — `Ġ` prefix (GPT-2), no-prefix word-initial + `##` continuation (BERT), `▁` prefix (T5). Reread chapters 02 (§ "Byte-level BPE"), 03 (§ "WordPiece"), and 04 (§ "What SentencePiece actually adds") if any of them surprises you.

### Step 2 — The leading-space bug (chapter 02)

```python
show("No leading space", "Hello")
show("Leading space",    " Hello")
```

**Expected output:** in GPT-2 (byte-level BPE), `"Hello"` and `" Hello"` produce *different* IDs — the second one typically encodes as a single `Ġhello`-shaped token. In BERT the two inputs produce the same IDs after the normaliser strips leading whitespace. In T5, the leading-space case maps the space to `▁`.

**Checkpoint:** reproduce the failure mode described in chapter 02's "Debugging BPE in the wild": prompt templates that concatenate strings without accounting for the leading space will *tokenise differently* under byte-level BPE. Record the two IDs and prove to yourself that they are not equal.

### Step 3 — Japanese, with and without whitespace (chapters 04-05)

```python
show("Japanese",  "新しいトークナイザーを設計しましょう。")
show("English",   "Let's design a new tokenizer.")
```

**Expected shape:**

- GPT-2 on Japanese: many tokens — byte-level BPE trained on English-heavy data burns 2-4 tokens per Han/kana character. Fertility explodes.
- BERT (uncased) on Japanese: likely one piece per character or `[UNK]` runs, depending on what made it into BERT's WordPiece vocabulary. This is *not* multilingual BERT; it was trained on English.
- T5 on Japanese: still English-leaning, but the SentencePiece pre-tokeniser keeps the sequence shorter than GPT-2's. Replace with `google/mt5-small` later in the lab if you want to see a properly multilingual Unigram vocabulary.

**Checkpoint:** before moving on, state in your own words why using an English-tuned tokenizer on Japanese text wastes the context window (chapter 01, invariant 2; chapter 04, "Chinese, Japanese, Korean (CJK)" and chapter 08, "Sequence-length budgets").

### Step 4 — Emoji and ZWJ sequences (chapter 05)

```python
show("Family emoji", "👨‍👩‍👧")
show("Mixed",        "I love 🎉 parties")
```

**Expected shape:**

- GPT-2 handles both inputs without `<unk>` — byte-level BPE has a 256-byte base alphabet, so *no* UTF-8 sequence is unrepresentable (chapter 02).
- BERT's WordPiece will usually emit `[UNK]` for the emoji or decompose to a near-useless sequence; recall that WordPiece is **not** byte-level and a single unmappable substring makes the whole word `[UNK]` (chapter 03's `wordpiece_encode` loop).
- T5's SentencePiece handles both via `byte_fallback`.

**Checkpoint:** you have just seen the practical consequence of "byte-level BPE eliminates `<unk>` entirely" (chapter 02, summary) and "WordPiece is not byte-level" (chapter 03). Save one example that triggers `[UNK]` in BERT; you will need it in Step 6.

### Step 5 — Measure fertility across domains (chapter 06)

Add a fertility helper and run it on three mini-corpora:

```python
def fertility(tokenizer, texts):
    total_tokens = sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
    total_words  = sum(len(t.split()) for t in texts)
    return total_tokens / max(total_words, 1)

CORPORA = {
    "english": [
        "The quick brown fox jumps over the lazy dog.",
        "Tokenization is the first and most consequential step in NLP.",
        "Context windows are measured in tokens, not characters.",
    ],
    "japanese": [
        "新しいトークナイザーを設計しましょう。",
        "文脈窓はトークン数で測られます。",
        "単語ではなくトークン数です。",
    ],
    "code": [
        "def add(a, b):\n    return a + b",
        "for i in range(10):\n    print(i ** 2)",
        "class Tokenizer:\n    def __init__(self, vocab):\n        self.vocab = vocab",
    ],
}

for corpus_name, texts in CORPORA.items():
    print(f"\nfertility on {corpus_name}:")
    for name, tok in TOKENIZERS.items():
        print(f"  {name:28s} {fertility(tok, texts):.2f} tokens/word")
```

**Expected shape of the numbers (not exact values — your job is to observe the ordering, not to hit a target):**

- On English, all three tokenizers should be around 1.3-1.8 tokens/word. The gap is small.
- On Japanese, GPT-2's byte-level BPE should balloon (several tokens per "word" because whitespace-split "words" are very long in CJK). T5 tends to be better; BERT-uncased is somewhere in between but produces many `[UNK]`s which the counter will still count.
- On code, all three are noisy but GPT-2 tends to be most compact on typical Python because its training corpus had code.

**Checkpoint:** verify chapter 01's invariant 2 ("sequence length is measured in tokens, not characters"): the *same documents* take a wildly different number of tokens depending on the tokenizer. This is the motivation for chapter 06's domain-tokenizer discussion and for chapter 08's "Sequence-length budgets from the tokenizer's side".

### Step 6 — Round-trip losslessness (chapter 06)

```python
def roundtrip(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids, skip_special_tokens=True)

SAMPLES = [
    "Hello, world!",
    "  leading  and  trailing  spaces  ",
    "I love 🎉 parties",
    "新しいトークナイザー",
]

for s in SAMPLES:
    print(f"\ninput: {s!r}")
    for name, tok in TOKENIZERS.items():
        rt = roundtrip(tok, s)
        ok = "OK " if rt == s else "LOSS"
        print(f"  [{ok}] {name:28s} {rt!r}")
```

**Expected shape:**

- GPT-2 should round-trip the space-heavy sample and the emoji perfectly — byte-level BPE is designed to.
- BERT's uncased WordPiece will *not* round-trip: casing and leading/trailing whitespace are lost, and the emoji likely becomes `[UNK]` on decode.
- T5's SentencePiece round-trips the Unicode cases, but note that any normalisation rule (`nmt_nfkc`) is applied, so the output may be the NFKC-normalised form of the input.

**Checkpoint:** reconcile what you see against chapter 06's "Round-trip lossiness" section — "SentencePiece is designed to guarantee it; byte-level BPE also achieves it if the pre-tokeniser is set correctly; WordPiece typically does not (whitespace and casing are lost)."

### Step 7 — Inspect the special-token picture (chapters 02, 06, 07)

```python
for name, tok in TOKENIZERS.items():
    print(f"\n{name}:")
    print(f"  vocab size:      {tok.vocab_size}")
    print(f"  model_max_length: {tok.model_max_length}")
    print(f"  special tokens:  {tok.all_special_tokens}")
```

**Expected shape:**

- GPT-2 reports a ~50k vocab and `<|endoftext|>` as its sole special token (chapter 02's `special_tokens` discussion).
- BERT reports ~30k vocab and the full `[CLS] [SEP] [PAD] [MASK] [UNK]` set (chapter 07's encoder-only pretraining conventions).
- T5 reports ~32k vocab and `</s> <pad> <unk>` plus sentinel `<extra_id_0>...` tokens used for span-corruption pretraining (chapter 07's "Pretraining objectives" for encoder-decoder).

**Checkpoint:** the special-token inventory alone tells you which transformer family a tokenizer was built for. You should be able to glance at a tokenizer's `all_special_tokens` list and predict whether it was trained with MLM, span corruption, or next-token prediction.

## What to hand in

A short note (one page) containing:

1. The token lists from Step 1 for all three tokenizers, side by side.
2. A one-line explanation for each of the three "whitespace markers": `Ġ`, `##`, `▁`.
3. The two IDs from Step 2 that prove the leading-space bug, with one sentence on when a prompt template would hit it in production.
4. The fertility table from Step 5.
5. One sentence per tokenizer explaining what you would *not* use it for, based on what you saw in Steps 3, 4, and 6.

## Where to go next

- If Step 3 shocked you, read chapter 04's "Choosing a scheme per language family" and run the lab a second time with `xlm-roberta-base` or `google/mt5-small` in place of `bert-base-uncased` / `t5-small`.
- To train your own domain-adapted tokenizer rather than observe pretrained ones, work through [`exercise-04`](../exercises/exercise-04-domain-adapted-tokenizer-training.md).
- Chapter 08 builds on Step 5's fertility numbers to compute concrete context-window budgets.
