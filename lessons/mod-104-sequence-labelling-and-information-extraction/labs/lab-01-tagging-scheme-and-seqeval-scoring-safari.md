# Lab 01 · Tagging-Scheme and seqeval Scoring Safari

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapters [02](../02-tagging-schemes-and-entity-level-evaluation-with-seqeval.md) and [03](../03-subword-to-word-alignment-for-transformer-ner.md).
- Python 3.10+.
- `pip install "datasets>=2.14" "seqeval>=1.2" "evaluate>=0.4" "transformers>=4.40"`.
- No GPU required. No training happens in this lab.

## Objective

Chapters 02 and 03 make several claims about tagging schemes, strict vs. lenient seqeval, and subword alignment — each with a number attached ("1–2 F1 difference," "lenient over-counts," "every continuation subword at `-100`"). In this lab you *measure* those claims on CoNLL-2003 itself, so you can walk into your first NER project with a prior for which choices actually move the needle.

By the end you should be able to:

- Convert a BIO tag sequence to BIOES and back and show the two agree on span sets via `seqeval`.
- Produce the exact F1 delta between `mode="strict"` and `mode="default"` on a canned prediction set.
- Audit 20 aligned examples and point at a continuation subword, the `-100` on it, and the round-trip back to the word label.
- Show one example where `is_split_into_words=False` on an already-tokenised corpus silently misassigns labels.

Unlike [`exercise-01`](../exercises/exercise-01-ner-with-subword-alignment-and-seqeval.md), which asks you to *train* a workhorse tagger end-to-end and run seed variance, this lab stays pre-training — it is a guided observation of the data, the scheme machinery, and the alignment recipe.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "datasets>=2.14" "seqeval>=1.2" "evaluate>=0.4" "transformers>=4.40"
```

Create a working file `scheme_safari.py`:

```python
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from seqeval.metrics import f1_score, classification_report
from seqeval.scheme import IOB2, IOBES

ds = load_dataset("conll2003")
label_names = ds["train"].features["ner_tags"].feature.names
id2label = {i: n for i, n in enumerate(label_names)}

def ids_to_tags(id_seq):
    return [id2label[i] for i in id_seq]

train_tags = [ids_to_tags(ex["ner_tags"]) for ex in ds["train"]]
val_tags   = [ids_to_tags(ex["ner_tags"]) for ex in ds["validation"]]

print(f"train sentences = {len(train_tags)}  val sentences = {len(val_tags)}")
print(f"label_names ({len(label_names)}) = {label_names}")
```

CoNLL-2003 ships in IOB2 (BIO). Everything below runs on this split.

## Steps

### Step 1 — BIO ↔ BIOES conversion round-trip (chapter 02)

Chapter 02 names BIOES as "BIO relabelled with an explicit end signal" and claims the two schemes describe the *same* span set. Prove it: convert BIO to BIOES, back to BIO, and confirm `seqeval` agrees on the span set in both representations.

```python
def bio_to_bioes(tags):
    out = tags[:]
    n = len(tags)
    for i, tag in enumerate(tags):
        if tag == "O":
            continue
        kind, typ = tag[0], tag[2:]
        nxt = tags[i + 1] if i + 1 < n else "O"
        nxt_typ = nxt[2:] if nxt not in ("O",) else None
        if kind == "B":
            if nxt.startswith("I-") and nxt_typ == typ:
                out[i] = f"B-{typ}"           # keep as begin, chapter 02 BIOES
            else:
                out[i] = f"S-{typ}"           # single-token entity → S
        elif kind == "I":
            if nxt.startswith("I-") and nxt_typ == typ:
                out[i] = f"I-{typ}"
            else:
                out[i] = f"E-{typ}"           # last token of a multi-token entity
    return out

def bioes_to_bio(tags):
    out = []
    for tag in tags:
        if tag == "O":
            out.append("O")
        elif tag.startswith(("S-", "B-")):
            out.append("B-" + tag[2:])
        else:  # I- or E-
            out.append("I-" + tag[2:])
    return out

# Sanity check on a known-hard example (two adjacent same-type entities)
example_bio = ["B-PER", "B-PER", "O", "B-ORG", "I-ORG", "I-ORG", "O"]
print("BIO   :", example_bio)
print("BIOES :", bio_to_bioes(example_bio))
print("round :", bioes_to_bio(bio_to_bioes(example_bio)))
```

Run on the validation split and confirm the span sets agree:

```python
val_bioes = [bio_to_bioes(t) for t in val_tags]
val_bio_round = [bioes_to_bio(t) for t in val_bioes]

# Identical spans: compare "self-prediction" F1 of each representation against val_tags.
print("\nStep 1 — scheme round-trip F1 (should be 1.00 on both)")
print(" BIO     → BIO     :", f1_score(val_tags, val_tags,   mode="strict", scheme=IOB2))
print(" BIOES   → BIOES   :", f1_score(val_bioes, val_bioes, mode="strict", scheme=IOBES))
print(" BIO     → BIOES→BIO:", f1_score(val_tags, val_bio_round, mode="strict", scheme=IOB2))
```

**Expected shape:** all three F1 numbers are `1.0`. The `B-PER B-PER` toy stays as two adjacent single-token entities under BIOES (`S-PER S-PER`) — chapter 02's "two adjacent same-type entities stay distinct because the second one starts with a fresh `B-`" claim holds through the round-trip.

**Checkpoint:** state in one line why IO alone (dropping `B-` entirely) cannot survive this round-trip on `B-PER B-PER`. Chapter 02's one-paragraph treatment of IO has the answer.

### Step 2 — Strict vs. lenient seqeval on a broken tag sequence (chapter 02)

Chapter 02 claims lenient mode can over-count F1 by 1–2 points on messy tag sequences from BIO-trained softmax heads. Construct the mess directly and measure:

```python
# Gold: three entities across two sentences.
y_true = [
    ["B-PER", "I-PER", "O", "B-ORG", "I-ORG", "I-ORG", "O"],
    ["O",     "B-LOC", "O"],
]
# Predicted: the second sentence is perfect; the first has two kinds of
# BIO-invalid output a softmax head routinely emits.
y_pred = [
    # (1) broken span: starts with I-PER (no preceding B-PER).
    # (2) truncated multi-token: O instead of final I-ORG.
    ["I-PER", "I-PER", "O", "B-ORG", "I-ORG", "O",     "O"],
    ["O",     "B-LOC", "O"],
]

print("\nStep 2 — strict vs. default (lenient) seqeval")
print(" strict  :", f1_score(y_true, y_pred, mode="strict", scheme=IOB2))
print(" default :", f1_score(y_true, y_pred))  # chapter 02: lenient default
print()
print(" strict report (CoNLL-comparable):")
print(classification_report(y_true, y_pred, mode="strict", scheme=IOB2))
print(" lenient report:")
print(classification_report(y_true, y_pred))
```

**Expected shape:**

- The `strict` F1 is **lower** than the `default` F1. Chapter 02's explanation is directly visible here: lenient mode happily parses the broken `I-PER I-PER` span as if it had begun with `B-PER` and credits it as a correct PER span, while strict refuses to count a span that starts with `I-`.
- The CoNLL-comparable number is the strict one; the lenient one is Hugging Face `evaluate.load("seqeval")`'s default.

**Checkpoint:** write down the F1 delta you observed. Then state in one line what reporting strict-only vs. lenient-only would do to a leaderboard comparison between two models — chapter 02 has the "1–2 F1 points" sentence that matches this behaviour.

### Step 3 — Subword alignment audit on CoNLL-2003 (chapter 03)

Chapter 03 says: before you train, print 20 aligned examples and check them by hand. Do it here on a real tokeniser against the real corpus:

```python
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

def align(words, word_tags, variant="A"):
    """Variant A: first-subword-only, continuations -> -100."""
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128)
    word_ids = enc.word_ids()
    labels = []
    prev = None
    for wid in word_ids:
        if wid is None:
            labels.append(-100)
        elif wid != prev:
            labels.append(word_tags[wid])
        else:
            labels.append(-100)                 # variant A continuation
        prev = wid
    return enc, labels, word_ids

def align_variant_c(words, word_tags, label_names):
    """Variant C: continuation subwords get word's label, converted B- → I-."""
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=128)
    word_ids = enc.word_ids()
    labels = []
    prev = None
    for wid in word_ids:
        if wid is None:
            labels.append(-100)
        elif wid != prev:
            labels.append(word_tags[wid])
        else:
            tag = label_names[word_tags[wid]]
            if tag.startswith("B-"):
                labels.append(label_names.index("I-" + tag[2:]))
            else:
                labels.append(word_tags[wid])
        prev = wid
    return enc, labels, word_ids

# Pick an example with multi-subword entities ("hemorrhage"-style doesn't live
# in CoNLL; a long organisation name does).
sample = next(ex for ex in ds["train"] if len(ex["tokens"]) > 5
              and any(label_names[t].startswith("B-ORG") for t in ex["ner_tags"]))

words, tags_ids = sample["tokens"], sample["ner_tags"]
enc_A, labels_A, word_ids = align(words, tags_ids, variant="A")
enc_C, labels_C, _        = align_variant_c(words, tags_ids, label_names)

pieces = tokenizer.convert_ids_to_tokens(enc_A["input_ids"])

print("\nStep 3 — alignment audit (variant A vs. variant C)")
print(f"{'piece':>14}  {'word_id':>7}  {'A-label':>8}  {'C-label':>8}")
for p, wid, la, lc in zip(pieces, word_ids, labels_A, labels_C):
    la_s = "-100" if la == -100 else id2label[la]
    lc_s = "-100" if lc == -100 else id2label[lc]
    print(f"{p:>14}  {str(wid):>7}  {la_s:>8}  {lc_s:>8}")
```

Hand-run the chapter 03 audit checklist on this output:

- [ ] `[CLS]` and `[SEP]` are `-100`.
- [ ] The first subword of every multi-subword entity has the right `B-`/`I-` tag.
- [ ] Variant A: continuation subwords are `-100`.
- [ ] Variant C: continuation subwords are a valid `I-X` (never `B-X`).
- [ ] Re-decode: for each word, drop `-100`s and re-emit one tag per word; the re-emitted tags match `word_tags` exactly.

```python
def word_restore(word_ids, label_ids):
    out, seen = [], set()
    for wid, lid in zip(word_ids, label_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        out.append(lid)
    return out

restored = word_restore(word_ids, labels_A)
assert restored == tags_ids, "variant A word-restore must round-trip"
restored_c = word_restore(word_ids, labels_C)
assert restored_c == tags_ids, "variant C word-restore must round-trip"
print("\nAudit checks passed on this example.")
```

**Expected shape:** both asserts pass; the printed table shows `[CLS]` and `[SEP]` at `-100`, every continuation subword at `-100` under A, and under C every continuation at a corresponding `I-*` (never `B-*`). Chapter 03's "convert_b_to_i" guard is exactly the line that makes variant C's continuation `I-ORG` rather than `B-ORG` when the word's own label is `B-ORG`.

**Checkpoint:** copy one row where variant A shows `-100` and variant C shows `I-ORG`. State in one line which variant you would pick for a domain corpus with heavy subword splitting — chapter 03 has a recommendation.

### Step 4 — The `is_split_into_words=False` footgun (chapter 03)

Chapter 03 lists wrong `is_split_into_words` as the #1 "my NER is 20 F1 points below the paper" bug. Reproduce it:

```python
words = sample["tokens"]
joined = " ".join(words)

enc_right = tokenizer(words,  is_split_into_words=True,  truncation=True, max_length=128)
enc_wrong = tokenizer(joined, is_split_into_words=False, truncation=True, max_length=128)

print("\nStep 4 — is_split_into_words bug reproduction")
print(f"Right (is_split_into_words=True ) word_ids: {enc_right.word_ids()}")
print(f"Wrong (is_split_into_words=False) word_ids: {enc_wrong.word_ids()}")
```

**Expected shape:** `enc_right.word_ids()` returns a run of integers one-per-word (plus `None` for specials). `enc_wrong.word_ids()` behaves differently — `tokenizers` may still populate per-subword IDs, but they are no longer indices into your *original* word list, so looking up `word_tags[wid]` with the wrong indexing silently misassigns labels. The bug passes `assert len(word_ids) == len(input_ids)` and training proceeds; the model learns garbage.

**Checkpoint:** inspect both outputs side-by-side. If an alignment bug of this kind reached training, what would chapter 03's "20 aligned examples" audit catch *that* `seqeval` on dev would not? Write one sentence. (Hint: chapter 03's "Pitfalls that only show up when you audit" section.)

### Step 5 — Per-type F1 is where the regression hides (chapter 02)

Chapter 02 says: "a model that regresses 15 F1 on MISC while gaining 2 F1 on PER + ORG can post the same micro-F1 as the previous version — the per-type breakdown is what surfaces this." Simulate it.

```python
# Build two canned predictors against the first 100 val sentences.
y_true_100 = val_tags[:100]

def perfect_but_drop(tags, dropped_type):
    """Return a prediction that is perfect except it labels every token
    inside entities of `dropped_type` as O."""
    out = []
    for seq in tags:
        new_seq = []
        for t in seq:
            if t != "O" and t[2:] == dropped_type:
                new_seq.append("O")
            else:
                new_seq.append(t)
        out.append(new_seq)
    return out

y_pred_misc_blind = perfect_but_drop(y_true_100, "MISC")
y_pred_loc_blind  = perfect_but_drop(y_true_100, "LOC")

print("\nStep 5 — per-type-F1 as a regression canary")
print(" MISC-blind overall F1 (micro)  :",
      f1_score(y_true_100, y_pred_misc_blind, mode="strict", scheme=IOB2))
print(" LOC-blind  overall F1 (micro)  :",
      f1_score(y_true_100, y_pred_loc_blind,  mode="strict", scheme=IOB2))
print()
print(" MISC-blind per-type:")
print(classification_report(y_true_100, y_pred_misc_blind, mode="strict", scheme=IOB2))
print(" LOC-blind per-type:")
print(classification_report(y_true_100, y_pred_loc_blind,  mode="strict", scheme=IOB2))
```

**Expected shape:** the overall micro-F1 numbers for the two "blind" predictors are close (because the micro average pools TP/FP/FN across types), but the per-type tables immediately show which type collapsed to zero. This is chapter 02's "per-type table is where regressions hide" claim in miniature.

**Checkpoint:** write one line describing which per-type F1 table you would surface in a model-quality dashboard, and which micro/macro aggregate you would put next to it. Chapter 02's convention is to report both.

### Step 6 — The `-100` filter and why evaluation forgets continuations

Chapter 02's `compute_metrics` snippet filters `-100` labels before handing predictions to `seqeval`. Confirm what happens if you forget:

```python
# Build fake subword-level predictions in two shapes.
subword_true  = [-100, 1, 2, -100, -100, 0, 3, 4, 4, 0, -100]  # labels
subword_pred  = [   0, 1, 2,    0,    0, 0, 3, 4, 4, 0,    0]  # argmaxes include junk at -100 positions

# Right: filter -100 before converting to tags for seqeval.
def filtered(preds, labels):
    return [id2label[p] for p, l in zip(preds, labels) if l != -100]

right_true = filtered(subword_true, subword_true)  # drops -100 self-matches
right_pred = filtered(subword_pred, subword_true)

# Wrong: don't filter at all; feed the full subword tag stream.
def unfiltered(preds):
    return [id2label[p] if p >= 0 else "O" for p in preds]

wrong_true = unfiltered(subword_true)
wrong_pred = unfiltered(subword_pred)

print("\nStep 6 — -100 filter effect")
print(" right strict F1 :", f1_score([right_true], [right_pred], mode="strict", scheme=IOB2))
print(" wrong strict F1 :", f1_score([wrong_true], [wrong_pred], mode="strict", scheme=IOB2))
```

**Expected shape:** the "wrong" number is noticeably off because continuation subwords (meant to be ignored) now introduce spurious `O`-vs-non-`O` transitions that change the parsed span set. Chapter 03's advice — "any position labelled `-100` contributes nothing to the loss or accuracy" — is about *filtering before scoring*, not just skipping during training.

**Checkpoint:** state in one line why forgetting the `-100` filter at eval time can still produce an F1 that looks plausible on dev. (Hint: chapter 03's "The metric averages over `-100`-filtered positions, and broken alignment often leaves those positions correct.")

## What to hand in

A one-page note containing:

1. The strict-vs-default F1 delta you recorded in **Step 2** on the toy broken prediction, and one line on which one is the CoNLL-comparable number.
2. One row from the **Step 3** audit where variant A shows `-100` and variant C shows an `I-*` tag, plus one line on which variant you would pick for a biomedical corpus.
3. One sentence from **Step 4** on what the chapter 03 alignment-audit checklist would catch that dev `seqeval` would not.
4. The per-type F1 table from **Step 5** for either the MISC-blind or LOC-blind predictor, with one line on why reporting only micro-F1 could hide this regression.

## Where to go next

- With the alignment and scoring machinery under your fingertips, work through [`exercise-01`](../exercises/exercise-01-ner-with-subword-alignment-and-seqeval.md) to train the workhorse tagger end-to-end and report seed variance.
- Chapter [05](../05-crf-heads-and-structured-decoders.md) builds on this scheme vocabulary — [`lab-02`](lab-02-bio-repair-and-constrained-viterbi-safari.md) measures the actual cost of the BIO-invalid-transition problem on a pretrained model's output and the two "poor man's CRF" fixes.
- [`lab-03`](lab-03-sliding-window-stride-and-cross-window-dedup-safari.md) carries the entity-level F1 reporting you set up here into a document-level sliding-window inference loop.
