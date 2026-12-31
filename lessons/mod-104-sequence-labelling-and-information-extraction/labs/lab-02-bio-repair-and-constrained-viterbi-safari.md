# Lab 02 · BIO-Repair and Constrained-Viterbi Safari

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapters [02](../02-tagging-schemes-and-entity-level-evaluation-with-seqeval.md), [04](../04-token-classification-ner-the-workhorse-recipe.md), and [05](../05-crf-heads-and-structured-decoders.md).
- Python 3.10+.
- `pip install "transformers>=4.40" "datasets>=2.14" "seqeval>=1.2" "evaluate>=0.4" "torch>=2.1" numpy`.
- No GPU required (the model is a small fine-tuned BERT). First run will download `dslim/bert-base-NER` (~413 MB).

## Objective

Chapter 05 argues three claims with numbers attached:

1. A transformer with an independent-softmax head emits BIO-invalid transitions (`O → I-X`, `I-X → I-Y`) on ~0.5–3 % of tokens, each one a decoded false positive somewhere.
2. On top of a base-size transformer on a standard corpus, a learned CRF head typically moves F1 by ≤ 0.3 — within seed noise.
3. Constrained Viterbi (hardcoded BIO mask) matches a learned CRF within ~0.1 F1; "greedy argmax + BIO repair" captures nearly all of the benefit, is what most production pipelines actually run, and costs < 1 ms per sentence.

In this lab you *measure* claims 1 and 3 directly on `dslim/bert-base-NER` against CoNLL-2003. Claim 2 is a training-time claim — [`exercise-01`](../exercises/exercise-01-ner-with-subword-alignment-and-seqeval.md) is where you would verify it end-to-end — but you will see it from the other side: how little room the decoder actually has left on top of a well-trained softmax head.

Unlike [`exercise-01`](../exercises/exercise-01-ner-with-subword-alignment-and-seqeval.md) (full fine-tune + seed variance) and [`exercise-02`](../exercises/exercise-02-nested-and-document-level-ner.md) (span-based + long-context training), this lab stays inference-only on a pretrained checkpoint.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "transformers>=4.40" "datasets>=2.14" "seqeval>=1.2" "evaluate>=0.4" "torch>=2.1" numpy
```

Create a working file `decoder_safari.py`:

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
id2label = model.config.id2label  # 0..8 mapping to O, B-MISC, I-MISC, B-PER, ...
label_names = [id2label[i] for i in sorted(id2label)]
print("labels:", label_names)

ds = load_dataset("conll2003")
val = ds["validation"]

# CoNLL-2003 gold labels in dslim/bert-base-NER's label space.
hf_label_names = val.features["ner_tags"].feature.names
print("HF gold labels:", hf_label_names)
```

Both tag sets are BIO over the same {PER, ORG, LOC, MISC} ontology; they agree on label strings even if their integer IDs differ.

A small inference helper that returns (per-word argmax tags, per-word logit vectors):

```python
@torch.no_grad()
def run_sentence(words):
    enc = tokenizer(words, is_split_into_words=True, return_tensors="pt",
                    truncation=True, max_length=256)
    logits = model(**enc).logits[0]            # (seq_len, num_labels)
    word_ids = enc.word_ids()
    # First-subword-only decoding: match chapter 03 variant A at inference.
    first_pos, seen = [], set()
    for i, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        first_pos.append(i)
    word_logits = logits[first_pos].numpy()   # (num_words, num_labels)
    word_argmax = word_logits.argmax(-1)
    word_tags = [id2label[int(x)] for x in word_argmax]
    return word_tags, word_logits
```

## Steps

### Step 1 — Measure the raw invalid-transition rate (chapter 05)

Run the pretrained softmax head on the first 300 validation sentences and count how often it emits a BIO-invalid transition.

```python
def is_invalid_transition(prev, curr):
    """BIO-invalid pairs: O → I-X; I-X → I-Y where X != Y; B-X → I-Y where X != Y."""
    if curr.startswith("I-"):
        t = curr[2:]
        if prev == "O":
            return True
        if prev.startswith(("B-", "I-")) and prev[2:] != t:
            return True
    return False

N_SENTS = 300
pred_tags_all = []
gold_tags_all = []
invalid = total = 0

for ex in val.select(range(N_SENTS)):
    pred_tags, _ = run_sentence(ex["tokens"])
    pred_tags_all.append(pred_tags)
    gold_tags_all.append([hf_label_names[t] for t in ex["ner_tags"]])
    for i in range(1, len(pred_tags)):
        total += 1
        if is_invalid_transition(pred_tags[i - 1], pred_tags[i]):
            invalid += 1

print(f"\nStep 1 — invalid transitions on raw softmax argmax")
print(f" invalid/total = {invalid}/{total} = {invalid / total:.4%}")
```

**Expected shape:** on a well-trained base-size NER head, the invalid-transition rate on CoNLL-2003 dev is typically well under 3 % — but it is **not zero**. Chapter 05's claim is "0.5–3 % of tokens" on well-trained models. This is what the CRF or the BIO-repair post-processor exists to kill.

**Checkpoint:** write down the rate you observed. If your rate is substantially above 3 %, the model is less converged than `dslim/bert-base-NER` is reported to be, or your alignment code dropped the first-subword-only decode. Either is worth logging in your write-up before continuing.

### Step 2 — Greedy argmax F1 (the no-decoder baseline)

Score the raw argmax predictions with strict `seqeval`:

```python
f1_raw = f1_score(gold_tags_all, pred_tags_all, mode="strict", scheme=IOB2)
print(f"\nStep 2 — raw softmax argmax strict F1: {f1_raw:.4f}")
```

**Expected shape:** `dslim/bert-base-NER` was fine-tuned on CoNLL-2003, so the F1 should sit in the high-eighties / low-nineties on this validation slice. The exact number depends on which tag/ID maps agree between the gold and the model; if yours is much lower, double-check the label-name strings line up.

**Checkpoint:** record this F1. It is the floor the two decoders in Steps 3 and 4 have to beat (or at least match without breaking).

### Step 3 — "Greedy + BIO repair" post-processing (chapter 05)

Walk the output and coerce invalid transitions. This is chapter 05's recommended cheap fix:

```python
def repair_bio(tags):
    out, prev_type = [], None
    for tag in tags:
        if tag.startswith("I-"):
            t = tag[2:]
            if prev_type != t:
                tag = "B-" + t
            prev_type = t
        elif tag.startswith("B-"):
            prev_type = tag[2:]
        else:
            prev_type = None
        out.append(tag)
    return out

pred_tags_repaired = [repair_bio(t) for t in pred_tags_all]
f1_repaired = f1_score(gold_tags_all, pred_tags_repaired, mode="strict", scheme=IOB2)

changed = sum(1 for a, b in zip(pred_tags_all, pred_tags_repaired) if a != b)
print(f"\nStep 3 — greedy + BIO-repair")
print(f" sentences repaired:   {changed}/{len(pred_tags_all)}")
print(f" strict F1:            {f1_repaired:.4f}")
print(f" delta vs. raw:        {f1_repaired - f1_raw:+.4f}")
```

**Expected shape:** `pred_tags_repaired` differs from `pred_tags_all` exactly on sentences that contained the invalid transitions you counted in Step 1. F1 moves by a small positive amount (typically ≤ 0.1 F1 on CoNLL dev with a well-trained head) — chapter 05's "captures nearly all of the benefit" claim in miniature.

**Checkpoint:** quote one repaired sentence. Find the invalid transition the repair rewrote (e.g., an `O → I-ORG` coerced to `O → B-ORG`), and state in one line why the repair cannot make the model *worse* on a well-calibrated gold set. (Hint: it only rewrites BIO-invalid transitions that strict `seqeval` was already refusing to parse as entities.)

### Step 4 — Constrained Viterbi (the "poor man's CRF") decoder (chapter 05)

Chapter 05 gives a 20-line constrained-Viterbi that sets forbidden transitions to `-∞` on top of the softmax logits and takes the best path. Reproduce it per-sentence.

```python
def constrained_viterbi(logits, labels):
    n, k = logits.shape
    trans = np.zeros((k, k), dtype=np.float32)
    for i, curr in enumerate(labels):
        for j, nxt in enumerate(labels):
            if nxt.startswith("I-") and (
                curr == "O"
                or (curr.startswith(("B-", "I-")) and curr[2:] != nxt[2:])
            ):
                trans[i, j] = -np.inf
    dp = logits.copy()
    bp = np.zeros_like(dp, dtype=np.int64)
    for t in range(1, n):
        scores = dp[t - 1, :, None] + trans + logits[t, None, :]
        bp[t] = scores.argmax(axis=0)
        dp[t] = scores.max(axis=0)
    path = [int(dp[-1].argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(bp[t, path[-1]]))
    return [labels[p] for p in reversed(path)]

pred_tags_viterbi = []
for ex in val.select(range(N_SENTS)):
    _, word_logits = run_sentence(ex["tokens"])
    pred_tags_viterbi.append(constrained_viterbi(word_logits, label_names))

f1_viterbi = f1_score(gold_tags_all, pred_tags_viterbi, mode="strict", scheme=IOB2)
print(f"\nStep 4 — constrained Viterbi")
print(f" strict F1:               {f1_viterbi:.4f}")
print(f" delta vs. raw:           {f1_viterbi - f1_raw:+.4f}")
print(f" delta vs. BIO-repair:    {f1_viterbi - f1_repaired:+.4f}")
```

**Expected shape:** `constrained_viterbi` and `repair_bio` typically agree on the final tag sequence for most sentences, and the F1 delta between them is ~0.0–0.1 F1 on CoNLL dev. Chapter 05's "constrained Viterbi matches a learned CRF within 0.1 F1" + "greedy + BIO repair captures nearly all of it at inference" claims coexist here: the three F1s (raw, repair, Viterbi) sit inside a very narrow band.

**Checkpoint:** record the three F1 numbers side-by-side. Write one line answering: on *this* corpus and *this* model, is the extra complexity of Viterbi justified over BIO repair? Chapter 05 has a specific latency/complexity trade-off for the same question.

### Step 5 — Inference-latency comparison (chapter 05)

Chapter 05 calls constrained Viterbi "< 1 ms per sentence." Measure.

```python
def time_fn(fn, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best

# Warm-up on a small batch.
_ = run_sentence(val[0]["tokens"])

cached_logits = []
for ex in val.select(range(N_SENTS)):
    _, wl = run_sentence(ex["tokens"])
    cached_logits.append(wl)

def do_repair():
    return [repair_bio([label_names[int(i)] for i in wl.argmax(-1)])
            for wl in cached_logits]

def do_viterbi():
    return [constrained_viterbi(wl, label_names) for wl in cached_logits]

t_repair  = time_fn(do_repair)
t_viterbi = time_fn(do_viterbi)
print(f"\nStep 5 — decoder latency on {N_SENTS} sentences (cached logits)")
print(f" greedy + BIO repair : {t_repair * 1000:7.2f} ms total  ({t_repair / N_SENTS * 1000:.3f} ms/sent)")
print(f" constrained Viterbi : {t_viterbi * 1000:7.2f} ms total  ({t_viterbi / N_SENTS * 1000:.3f} ms/sent)")
```

**Expected shape:** both decoders are *much* faster than the encoder forward pass. BIO repair runs at microsecond scale per sentence; constrained Viterbi is `O(n × K²)` with `K = 9`, which on CoNLL sentences lands well under 1 ms/sent — consistent with chapter 05's claim. On your hardware the absolute numbers vary, but the ordering `repair ≤ viterbi ≪ encoder forward` should hold.

**Checkpoint:** if the forward pass took `~10 ms` per sentence and the decoder takes `~0.1 ms`, what fraction of your serving cost is decoding? Chapter 05 uses this ratio to argue the CRF "forward-backward cost" is rarely the right thing to optimise; write down which stage of the pipeline you would profile first for a latency win.

### Step 6 — Per-type F1 sanity check

Per-type F1 is where cross-decoder differences surface even when the micro number barely moves:

```python
print("\nStep 6 — per-type strict F1 across decoders")
print(" RAW (greedy argmax):")
print(classification_report(gold_tags_all, pred_tags_all,      mode="strict", scheme=IOB2))
print(" REPAIR (greedy + BIO repair):")
print(classification_report(gold_tags_all, pred_tags_repaired, mode="strict", scheme=IOB2))
print(" VITERBI (constrained):")
print(classification_report(gold_tags_all, pred_tags_viterbi,  mode="strict", scheme=IOB2))
```

**Expected shape:** per-type F1 differences across the three decoders are usually largest on the type that suffers most invalid transitions — often MISC (lots of adjacent-type confusions in CoNLL newswire) or ORG (long multi-token spans). Chapter 02's "per-type table is where regressions hide" and chapter 05's "learned-CRF gain concentrates where the transition prior matters" are the two frames you can defend this table with.

**Checkpoint:** look at any per-type row where the repair or Viterbi numbers differ visibly from raw. Pick one and write one line hypothesising which transition pattern (e.g., `O → I-MISC`, `I-ORG → I-LOC`) the decoder corrected.

## What to hand in

A one-page note containing:

1. The invalid-transition rate you observed in **Step 1**.
2. The three strict micro-F1 numbers from **Steps 2–4** (raw, BIO-repair, constrained Viterbi), with one line on whether the deltas match chapter 05's "within 0.1 F1 of each other" claim on this model.
3. The decoder-latency table from **Step 5** and one line on which stage of a serving pipeline you would profile first.
4. One per-type F1 row from **Step 6** where the decoder change matters, with a one-line hypothesis about which transition pattern it fixed.

## Where to go next

- Chapter [05](../05-crf-heads-and-structured-decoders.md) notes CRF gains concentrate on small domain corpora — [`exercise-01`](../exercises/exercise-01-ner-with-subword-alignment-and-seqeval.md) stretch goal "CRF head" is where you verify that training-time claim.
- [`exercise-02`](../exercises/exercise-02-nested-and-document-level-ner.md) extends this inference pipeline into sliding-window decoding for long documents — [`lab-03`](lab-03-sliding-window-stride-and-cross-window-dedup-safari.md) is the observational companion that measures stride and deduplication dials before you commit to a training recipe.
- The "LLM structured output" alternative to structured decoders (chapter [10](../10-schema-driven-structured-extraction-with-decoder-llms.md)) borrows the same "mask out invalid continuations" trick for JSON grammars — the constrained Viterbi you wrote here is the finite-state ancestor of that technique.
