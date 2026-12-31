# Lab 03 · Sliding-Window Stride and Cross-Window Dedup Safari

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapters [03](../03-subword-to-word-alignment-for-transformer-ner.md), [04](../04-token-classification-ner-the-workhorse-recipe.md), and [07](../07-document-level-and-long-context-ner.md).
- Python 3.10+.
- `pip install "transformers>=4.40" "datasets>=2.14" "seqeval>=1.2" "torch>=2.1" numpy`.
- No GPU required. First run downloads `dslim/bert-base-NER` (~413 MB).

## Objective

Chapter 07 names three solutions for documents that exceed the encoder's 512-position cap — sliding windows, long-context encoders, and hierarchical / coreference-augmented models — and claims sliding windows are "the pragmatic default" when entities are locally self-contained. It then lists four strategies for merging predictions across overlapping windows: **max-score wins**, **first-window wins**, **voting**, and **ensemble averaging of logits**. In this lab you *measure* three of those strategies on a synthetic long document built out of concatenated CoNLL-2003 sentences, so you can walk into a long-document IE project with numbers for:

- How much of your document the unstrided encoder silently drops.
- How often two overlapping windows disagree on a shared-region token (chapter 07's "cross-window disagreement rate").
- The micro-F1 delta between the dedup strategies under the same stride.

Unlike [`exercise-02`](../exercises/exercise-02-nested-and-document-level-ner.md) (which trains a sliding-window model from scratch on a real document-level corpus and compares against Longformer), this lab stays inference-only on a pretrained flat-NER checkpoint. The point is the stride-and-dedup dials, not the training recipe.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "transformers>=4.40" "datasets>=2.14" "seqeval>=1.2" "torch>=2.1" numpy
```

Create a working file `window_safari.py`:

```python
import time
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification
from seqeval.metrics import f1_score, classification_report
from seqeval.scheme import IOB2

MODEL = "dslim/bert-base-NER"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForTokenClassification.from_pretrained(MODEL).eval()
id2label = model.config.id2label
label_names = [id2label[i] for i in sorted(id2label)]

ds = load_dataset("conll2003")
val = ds["validation"]
hf_labels = val.features["ner_tags"].feature.names
```

Build one synthetic long document by concatenating many short CoNLL sentences end-to-end, so you know the gold tag sequence at every word position:

```python
rng = np.random.default_rng(42)
pick = rng.choice(len(val), size=120, replace=False)   # ~120 sentences
long_words, long_gold = [], []
for i in pick:
    ex = val[int(i)]
    long_words.extend(ex["tokens"])
    long_gold.extend(hf_labels[t] for t in ex["ner_tags"])

print(f"long doc: {len(long_words)} words, {sum(1 for t in long_gold if t != 'O')} entity tokens")
```

A tokenizer call that chunks the document into overlapping sub-sequences with configurable stride:

```python
def chunk_document(words, max_length, stride):
    enc = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        padding=False,
    )
    return enc
```

And a forward-pass helper that returns per-word logits for each chunk, keyed by the *document-wide* word index:

```python
@torch.no_grad()
def chunk_logits(enc, chunk_idx):
    input_ids = torch.tensor(enc["input_ids"][chunk_idx]).unsqueeze(0)
    attn = torch.tensor(enc["attention_mask"][chunk_idx]).unsqueeze(0)
    logits = model(input_ids=input_ids, attention_mask=attn).logits[0].numpy()
    word_ids = enc.word_ids(batch_index=chunk_idx)
    out = {}
    seen = set()
    for subword_pos, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        out[wid] = logits[subword_pos]
    return out  # {doc_word_idx -> logit vector}
```

## Steps

### Step 1 — The unstrided truncation tax (chapter 03 and 07)

Chapter 03 notes that `tokenizer(..., truncation=True, max_length=K)` silently drops subwords past position `K`. Measure how many entity tokens get dropped when you try to tag the whole document in a single 256-token window.

```python
enc_trunc = tokenizer(long_words, is_split_into_words=True, truncation=True, max_length=256)
word_ids_trunc = enc_trunc.word_ids()
kept = set(w for w in word_ids_trunc if w is not None)
dropped_entity_toks = sum(1 for i, t in enumerate(long_gold) if t != "O" and i not in kept)
total_entity_toks   = sum(1 for t in long_gold if t != "O")
print(f"\nStep 1 — unstrided truncation at max_length=256")
print(f" kept words:        {len(kept)}/{len(long_words)}")
print(f" dropped entity toks: {dropped_entity_toks}/{total_entity_toks} "
      f"({dropped_entity_toks / total_entity_toks:.1%})")
```

**Expected shape:** `max_length=256` keeps ~250 of the document's ~1 000+ words. The dropped-entity-tokens rate is usually 60–80 % — which is what chapter 07 means by "sliding windows are the pragmatic default" and what chapter 03 means by "if your entities cluster in the tail you can lose 5–20 % of the entities without noticing." The CoNLL-concatenated document used here makes the loss severe to drive the point home.

**Checkpoint:** write down the dropped-entity-tokens percentage. This is the floor you are trying to beat by introducing a stride.

### Step 2 — Stride sweep: does every word get seen? (chapter 07)

Chapter 07's reference tokenizer call uses `return_overflowing_tokens=True` with a `stride`. Confirm that at the right stride, every word appears in at least one chunk:

```python
print("\nStep 2 — stride sweep: word coverage")
for max_len, stride in [(256, 0), (256, 32), (256, 64), (256, 128), (384, 128)]:
    enc = chunk_document(long_words, max_length=max_len, stride=stride)
    covered = set()
    for c in range(len(enc["input_ids"])):
        wids = enc.word_ids(batch_index=c)
        covered.update(w for w in wids if w is not None)
    print(f" max_len={max_len}  stride={stride:3d}  chunks={len(enc['input_ids']):2d}  "
          f"coverage={len(covered)}/{len(long_words)}")
```

**Expected shape:** `stride=0` gives you only the first chunk's worth of words (same as Step 1). Any stride ≥ 32 with `return_overflowing_tokens=True` typically reaches 100 % coverage on a document of this length — the chunks simply walk down the document, overlapping by the stride. Chapter 07's claim that sliding-window inference is "correct — every token gets tagged; nothing is dropped" materialises here.

**Checkpoint:** record the smallest `stride` at which coverage reaches 100 %. Then note the chunk count for `stride=32` vs. `stride=128` — the overlap-vs-chunk-count tradeoff.

### Step 3 — Cross-window disagreement rate (chapter 07)

Chapter 07 defines the overlap disagreement rate — the fraction of overlap-region tokens where two windows predicted different tags — as the signal that something in your model or data is fragile (> 5 %). Measure it at one stride.

```python
def forward_all_chunks(enc):
    """Return a list of dicts [{doc_word_idx: logits}, ...], one per chunk."""
    return [chunk_logits(enc, c) for c in range(len(enc["input_ids"]))]

enc = chunk_document(long_words, max_length=256, stride=64)
chunk_predictions = forward_all_chunks(enc)
num_chunks = len(chunk_predictions)

disagreements = overlap_toks = 0
for c in range(num_chunks - 1):
    shared = set(chunk_predictions[c]) & set(chunk_predictions[c + 1])
    for w in shared:
        overlap_toks += 1
        a = chunk_predictions[c][w].argmax()
        b = chunk_predictions[c + 1][w].argmax()
        if a != b:
            disagreements += 1

print(f"\nStep 3 — cross-window disagreement at stride=64")
print(f" overlap tokens:   {overlap_toks}")
print(f" disagreements:    {disagreements}  ({disagreements / max(overlap_toks, 1):.2%})")
```

**Expected shape:** the disagreement rate is usually 0–3 % on clean CoNLL-style inputs — well under chapter 07's "> 5 % → something is fragile" line. The cases where it fires are usually at chunk boundaries where neither window has the full entity in context; this is exactly what max-score dedup exists to resolve.

**Checkpoint:** record the rate. Then write one line hypothesising what in the model or data would push this above 5 % — chapter 07 lists both model and data causes.

### Step 4 — Three merge strategies on one stride (chapter 07)

Chapter 07 enumerates four merge strategies; implement three of them and compare their micro-F1 on the full document.

```python
def merge_max_score(chunk_preds, n_words):
    """Pick the chunk whose top-1 softmax score for this word is highest."""
    out = [None] * n_words
    best_score = np.full(n_words, -np.inf)
    for pred in chunk_preds:
        for w, logits in pred.items():
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            s = probs.max()
            if s > best_score[w]:
                best_score[w] = s
                out[w] = int(logits.argmax())
    return out

def merge_first_window(chunk_preds, n_words):
    """The earliest window to cover a word wins."""
    out = [None] * n_words
    for pred in chunk_preds:  # chunks are already in document order
        for w, logits in pred.items():
            if out[w] is None:
                out[w] = int(logits.argmax())
    return out

def merge_logit_average(chunk_preds, n_words):
    """Average logits across every chunk that covers this word, then argmax."""
    acc = {}
    count = {}
    for pred in chunk_preds:
        for w, logits in pred.items():
            acc[w] = logits if w not in acc else acc[w] + logits
            count[w] = count.get(w, 0) + 1
    out = [None] * n_words
    for w, s in acc.items():
        out[w] = int((s / count[w]).argmax())
    return out

def tags_from_merged(merged):
    return [id2label[int(x)] if x is not None else "O" for x in merged]

n = len(long_words)
tag_sets = {
    "max_score":     tags_from_merged(merge_max_score(chunk_predictions, n)),
    "first_window":  tags_from_merged(merge_first_window(chunk_predictions, n)),
    "logit_average": tags_from_merged(merge_logit_average(chunk_predictions, n)),
}

print(f"\nStep 4 — merge-strategy micro-F1 (stride=64, max_len=256)")
for name, tags in tag_sets.items():
    f1 = f1_score([long_gold], [tags], mode="strict", scheme=IOB2)
    print(f" {name:14s}  strict F1 = {f1:.4f}")
```

**Expected shape:** on a clean, locally-self-contained document, all three strategies land within 0.5 F1 of one another. `logit_average` usually matches or edges `max_score`; `first_window` can lag slightly when boundary chunks lose entity context. Chapter 07's "Max-score wins is what most production pipelines run" is defensible precisely because the gap on in-distribution data is small — but the strategies you *could* have used matter the moment disagreement rises.

**Checkpoint:** record the three F1 numbers. Then write one line on which strategy you would ship and why — chapter 07 has a specific recommendation.

### Step 5 — Stride sensitivity on one strategy (chapter 07)

Chapter 07's "stride ≈ 0.33 × max_length" rule-of-thumb for sliding windows argues the stride is what buys cross-boundary recall, at ~1.3× compute vs. no overlap. Measure it under max-score dedup:

```python
print(f"\nStep 5 — stride sensitivity (max-score dedup, max_len=256)")
for stride in [0, 32, 64, 128]:
    enc = chunk_document(long_words, max_length=256, stride=stride)
    preds = forward_all_chunks(enc)
    merged = merge_max_score(preds, len(long_words))
    tags = tags_from_merged(merged)
    # Only score words that were actually covered.
    covered = [i for i, t in enumerate(tags) if t is not None]
    gold_cov = [long_gold[i] for i in covered]
    tag_cov  = [tags[i]      for i in covered]
    cov_pct = len(covered) / len(long_words)
    f1 = f1_score([gold_cov], [tag_cov], mode="strict", scheme=IOB2)
    print(f" stride={stride:3d}  chunks={len(enc['input_ids']):2d}  "
          f"coverage={cov_pct:.1%}  strict F1={f1:.4f}")
```

**Expected shape:**

- `stride=0` collapses to Step 1's single-window regime — full F1 on the ~25 % of words it covers, zero on the rest (your overall F1 drops accordingly if you score against the full gold).
- `stride=32/64/128` all reach 100 % coverage; F1 differences are small (fractions of a point) because the merge strategy irons over boundary disagreements.
- Compute cost (chunk count) scales roughly as `1 + (n - max_len) / stride` — the `1.3×` number in chapter 07 for `stride = 0.33 × max_len = 85` sits between the 32 and 128 rows.

**Checkpoint:** record the chunk counts and F1s for the four strides. State in one line which stride you would ship if your production budget allows a 1.3× encoder-forward cost — chapter 07's rule-of-thumb is the one to defend against.

### Step 6 — End-to-end wall-clock (chapter 07 trade-off)

Chapter 07 contrasts sliding-window ("~1.3× cost") with Longformer ("3–5× cost"). You cannot run a real Longformer in this lab without downloading another checkpoint, but you can at least nail the sliding-window number:

```python
print(f"\nStep 6 — sliding-window wall clock on {len(long_words)} words")
for stride in [0, 64, 128]:
    enc = chunk_document(long_words, max_length=256, stride=stride)
    t0 = time.perf_counter()
    preds = forward_all_chunks(enc)
    merged = merge_max_score(preds, len(long_words))
    dt = time.perf_counter() - t0
    print(f" stride={stride:3d}  chunks={len(enc['input_ids']):2d}  wall={dt * 1000:7.1f} ms")
```

**Expected shape:** wall clock scales roughly linearly with chunk count. At `stride=64` you pay ~1.5× the `stride=0` time for coverage of the whole document — within range of chapter 07's "~1.3×" claim once you account for the small fixed per-call overhead.

**Checkpoint:** write one line comparing your measured sliding-window overhead to chapter 07's "~1.3× cost for `stride = 0.33 × max_length`" claim. If the ratio is much higher, the fixed Python/tokenizer overhead is dominating — in production that absorbs into batched inference and the ratio tightens.

## What to hand in

A one-page note containing:

1. The dropped-entity-tokens percentage from **Step 1** — chapter 07's argument for sliding windows in one number.
2. The smallest stride that reached 100 % word coverage in **Step 2**, with the chunk-count delta between it and `stride=32`.
3. The cross-window disagreement rate from **Step 3**, with one line on whether it crosses chapter 07's "> 5 % → fragile" line.
4. The three merge-strategy F1s from **Step 4** and one line on which you would ship.
5. The stride-sensitivity table from **Step 5** and your recommended stride at a 1.3× compute budget.

## Where to go next

- [`exercise-02`](../exercises/exercise-02-nested-and-document-level-ner.md) trains a real sliding-window NER model end-to-end on a document-level corpus and compares it against Longformer — the natural next step after this inference-only safari.
- Chapter [07](../07-document-level-and-long-context-ner.md) notes decoder-LLM structured extraction (chapter [10](../10-schema-driven-structured-extraction-with-decoder-llms.md)) as the escape hatch past Longformer's context cap; [`exercise-05`](../exercises/exercise-05-schema-driven-structured-extraction-with-llms.md) builds that alternative and compares cost per document.
- The max-score dedup you wrote here generalises to chapter [11](../11-entity-linking-against-a-knowledge-base.md)'s "cross-document consistency" problem for entity linking — same shape, different keys in the dictionary.
