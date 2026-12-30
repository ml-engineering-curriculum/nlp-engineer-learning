# Lab 02 · fastText Dial and Quantisation Safari

**Duration:** ~50 minutes.
**Prerequisites:**

- Chapter [03](../03-fasttext-linear-classifier-with-subword-embeddings.md).
- Python 3.10+.
- `pip install fasttext "datasets>=2.14" numpy`.
- No GPU needed. fastText trains on CPU; `ag_news` is ~30 MB.

## Objective

Chapter 03 names a handful of fastText dials that actually matter — `wordNgrams`, `minn` / `maxn`, `lr`, `epoch`, `loss`, `bucket` — and promises two "killer features": character-n-gram OOV robustness and product-quantisation to under 10 MB. In this lab you reproduce each claim on one dataset:

- Train a vanilla fastText baseline and establish the "number to beat".
- Ablate `minn` / `maxn` on a typo-injected test set to see what character n-grams actually buy you.
- Sweep `lr` and `epoch` with the small grid chapter 03 recommends.
- Switch to multi-label with `loss="ova"` and recover the per-label threshold.
- Quantise and measure the size / accuracy trade-off chapter 03 advertises.

Unlike [`exercise-01`](../exercises/exercise-01-baseline-bake-off-logreg-fasttext-encoder.md), which puts fastText next to logreg and a fine-tuned encoder in a bake-off, this lab stays inside fastText and measures the dials.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install fasttext "datasets>=2.14" numpy
```

fastText reads one document per line in a `__label__<class> <text>` format. Build that once from AG News:

```python
import os, random, time, pathlib
import numpy as np
from datasets import load_dataset
import fasttext

random.seed(0)
pathlib.Path("data").mkdir(exist_ok=True)
LABELS = ["World", "Sports", "Business", "Sci/Tech"]

def write_single(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            text = r["text"].replace("\n", " ").strip()
            f.write(f"__label__{LABELS[r['label']]} {text}\n")

ds = load_dataset("ag_news")
train_val = list(ds["train"])
random.shuffle(train_val)
val_size = len(train_val) // 10
val_records, train_records = train_val[:val_size], train_val[val_size:]
write_single("data/train.txt", train_records)
write_single("data/val.txt",   val_records)
write_single("data/test.txt",  list(ds["test"]))
print(f"wrote: train={len(train_records)}  val={len(val_records)}  test={len(ds['test'])}")
```

Add a small helper to train and score:

```python
def train_and_score(label, **kw):
    t0 = time.perf_counter()
    model = fasttext.train_supervised(input="data/train.txt", thread=8, **kw)
    train_s = time.perf_counter() - t0
    val_p,  val_r,  _ = model.test("data/val.txt",  k=1)
    test_p, test_r, _ = model.test("data/test.txt", k=1)
    size_mb = os.path.getsize(path := f"data/model-{label.replace(' ', '_')}.bin") \
        if os.path.exists(path) else None
    model.save_model(f"data/model-{label.replace(' ', '_')}.bin")
    size_mb = os.path.getsize(f"data/model-{label.replace(' ', '_')}.bin") / (1024**2)
    print(f"  {label:38s}  train={train_s:5.1f}s  val_P@1={val_p:.4f}  "
          f"test_P@1={test_p:.4f}  size={size_mb:6.1f} MB")
    return model, val_p, test_p, size_mb
```

For a single-label task `P@1 = R@1 = accuracy`; chapter 03 uses this notation in its evaluation snippet.

## Steps

### Step 1 — The vanilla baseline (chapter 03)

Train with the defaults chapter 03 recommends and record the number every later run has to beat.

```python
print("\nStep 1 — baseline defaults")
train_and_score(
    "baseline-default",
    epoch=25, lr=0.5, wordNgrams=2, minn=3, maxn=6, dim=100, loss="softmax",
)
```

**Expected shape:** training takes tens of seconds to a couple of minutes on CPU; AG News test accuracy lands in a strong-but-not-encoder band (chapter 03 frames fastText as "often within 1–3 F1 points of a fine-tuned encoder"). Model size is in the hundreds of MB because of the character-n-gram hash table — chapter 03 calls this out and promises quantisation will crush it in Step 6.

**Checkpoint:** record `test_P@1` and `size_mb`. These are your baseline numbers.

### Step 2 — Character-n-gram OOV robustness (chapter 03)

Chapter 03 argues character n-grams are what let fastText represent `undecidable` when it has only seen `decidable`. Reproduce that claim by corrupting the test set with ~5 % character-level typos, then training two models — one with char n-grams, one without — and measuring the drop on noisy vs. clean inputs.

Write a noisy test file first:

```python
def corrupt(s, p=0.05):
    out, i = [], 0
    while i < len(s):
        r = random.random()
        if   r < p   and i + 1 < len(s): out.append(s[i+1]); out.append(s[i]); i += 2
        elif r < 2*p:                    i += 1              # drop
        else:                             out.append(s[i]);   i += 1
    return "".join(out)

with open("data/test.txt") as f_in, open("data/test_noisy.txt", "w") as f_out:
    for line in f_in:
        label, _, text = line.partition(" ")
        f_out.write(f"{label} {corrupt(text).strip()}\n")
```

Now train two variants and score both:

```python
print("\nStep 2 — character n-grams on / off, clean vs. noisy test")
for label, kw in [
    ("char_ngrams_off", dict(minn=0, maxn=0)),
    ("char_ngrams_3_6", dict(minn=3, maxn=6)),
]:
    model, _, test_p_clean, _ = train_and_score(
        label,
        epoch=25, lr=0.5, wordNgrams=2, dim=100, loss="softmax", **kw,
    )
    noisy_p, _, _ = model.test("data/test_noisy.txt", k=1)
    print(f"      {label:20s}  clean_P@1={test_p_clean:.4f}  noisy_P@1={noisy_p:.4f}  "
          f"delta={noisy_p - test_p_clean:+.4f}")
```

**Expected shape:**

- Clean test accuracy is similar across both — AG News has a clean vocabulary and little OOV, so the character n-grams aren't earning their keep on the clean split.
- On the *noisy* split, `char_ngrams_off` drops more than `char_ngrams_3_6`. That gap is the chapter's "subword n-grams reconstruct `undecidable` from `decidable`" claim: character fragments survive typos where whole words do not.

**Checkpoint:** record the two clean / noisy pairs and the delta. State in one line which production input domains (social media, user-generated content, biomedical text) chapter 03 lists as the morphology/OOV wins.

### Step 3 — Sweep `lr` and `epoch` (chapter 03)

Chapter 03 says fastText trains with SGD and the two dials that most often matter are `lr` and `epoch`. Sweep its recommended ranges:

```python
print("\nStep 3 — lr / epoch sweep")
best = (None, -1.0)
for lr in [0.1, 0.5, 1.0]:
    for ep in [5, 25]:
        _, val_p, test_p, _ = train_and_score(
            f"lr{lr}-ep{ep}", epoch=ep, lr=lr, wordNgrams=2, minn=3, maxn=6,
            dim=100, loss="softmax",
        )
        if val_p > best[1]: best = ((lr, ep, test_p), val_p)
print(f"\n  best on val: lr={best[0][0]}, epoch={best[0][1]} → test_P@1={best[0][2]:.4f}")
```

**Expected shape:**

- Too few epochs under-fits; very high `lr` on short training overshoots. The chapter's framing is that fastText's optimum is inside `lr ∈ [0.1, 1.0]` and `epoch ∈ [5, 25]` for most corpora — you should see the winner inside that box.
- Larger `epoch` at `lr=0.5` typically beats smaller `epoch` at any `lr` on AG News, which fits "5–25 epochs for large corpora" from the chapter.

**Checkpoint:** record the best (`lr`, `epoch`) on validation and the test `P@1`. Resist the temptation to pick on the test set — chapter 03's section on dials makes the `lr`-first sweep rule explicit.

### Step 4 — Multi-label with `loss="ova"` (chapter 03)

AG News is single-label, but chapter 03 insists multi-label needs `loss="ova"` (one-vs-all, independent sigmoids) rather than `softmax`. Simulate a plausible multi-label scenario: assign *two* labels to each example by also tagging its text with a coarse `__label__long` or `__label__short` marker based on word count. This is contrived, but it is enough to demonstrate the mechanism and to practise the per-label threshold API from chapter 03.

```python
def write_multilabel(src_lines, dst):
    with open(dst, "w", encoding="utf-8") as f:
        for line in src_lines:
            label, _, text = line.strip().partition(" ")
            tag_len = "__label__long" if len(text.split()) >= 30 else "__label__short"
            f.write(f"{label} {tag_len} {text}\n")

for split in ["train", "val", "test"]:
    with open(f"data/{split}.txt") as src:
        write_multilabel(src.readlines(), f"data/{split}_multi.txt")

print("\nStep 4 — multi-label with loss='ova'")
model = fasttext.train_supervised(
    input="data/train_multi.txt",
    epoch=25, lr=0.5, wordNgrams=2, minn=3, maxn=6, dim=100,
    loss="ova", thread=8,
)

# Chapter 03's prediction API with a probability threshold:
sample = "Microsoft said quarterly earnings beat analysts' expectations " \
         "on strong cloud demand."
labels_at_05, probs_at_05 = model.predict(sample, k=-1, threshold=0.5)
labels_at_02, probs_at_02 = model.predict(sample, k=-1, threshold=0.2)
print(f"  threshold=0.5 → {list(zip(labels_at_05, probs_at_05.round(3)))}")
print(f"  threshold=0.2 → {list(zip(labels_at_02, probs_at_02.round(3)))}")
```

**Expected shape:**

- At `threshold=0.5` you get a *subset* of labels — usually the topic label and maybe `__label__long` if it clearly applies. The point is that the prediction set has **variable size**, not exactly one label. If you had trained this with `loss="softmax"` and multi-tagged inputs, every prediction would have been one label — the silent bug chapter 03 (and chapter 05) warns about.
- Lowering the threshold to `0.2` includes borderline labels. Chapter 03 says explicitly: "choose the threshold with the techniques from chapter 07, not 0.5 by default."

**Checkpoint:** state in one line why `loss="softmax"` is the wrong choice for this data, in your own words, grounded in chapter 03's description of what softmax does. Chapter 07 takes the threshold decision from here.

### Step 5 — Hierarchical softmax (`loss="hs"`) for throughput (chapter 03)

Even on four classes, you can observe the training-time speedup chapter 03 predicts from arranging the labels as a Huffman tree. Train side-by-side:

```python
print("\nStep 5 — softmax vs. hierarchical softmax (training time)")
for loss in ["softmax", "hs"]:
    t0 = time.perf_counter()
    m = fasttext.train_supervised(
        input="data/train.txt",
        epoch=25, lr=0.5, wordNgrams=2, minn=3, maxn=6, dim=100, loss=loss,
        thread=8,
    )
    dt = time.perf_counter() - t0
    val_p, _, _ = m.test("data/val.txt", k=1)
    print(f"  loss={loss:8s}  train={dt:5.1f}s  val_P@1={val_p:.4f}")
```

**Expected shape:**

- `loss="hs"` is faster. The gap is modest at `K=4`; chapter 03 says the asymptotic story is `O(K)` vs. `O(log K)`, so the win scales with `K`. Four classes is a deliberately conservative test case — the real win is at `K = 100 000`.
- Hierarchical softmax usually loses a small amount of accuracy on tail classes. On AG News with balanced classes you'll see a very small delta.

**Checkpoint:** record the training-time pair. In your write-up, state why `loss="hs"` is *not* the default for small label sets — the throughput win is in the limit.

### Step 6 — Quantisation shrinks the model (chapter 03)

Chapter 03's last big claim: product quantisation collapses the model from hundreds of MB to under 10 MB with < 1 % accuracy loss on the paper's benchmarks. Reproduce it on your baseline:

```python
print("\nStep 6 — product quantisation")
baseline = fasttext.train_supervised(
    input="data/train.txt",
    epoch=25, lr=0.5, wordNgrams=2, minn=3, maxn=6, dim=100, loss="softmax",
    thread=8,
)
baseline.save_model("data/baseline.bin")
unquant_size = os.path.getsize("data/baseline.bin") / (1024**2)
unquant_p, _, _ = baseline.test("data/test.txt", k=1)

baseline.quantize(input="data/train.txt", qnorm=True, retrain=True, cutoff=100_000)
baseline.save_model("data/baseline.ftz")
quant_size = os.path.getsize("data/baseline.ftz") / (1024**2)
quant_p, _, _ = baseline.test("data/test.txt", k=1)

print(f"  unquantised  size={unquant_size:7.1f} MB  test_P@1={unquant_p:.4f}")
print(f"  quantised    size={quant_size:7.2f} MB  test_P@1={quant_p:.4f}")
print(f"  shrink={unquant_size / quant_size:5.1f}×   accuracy_delta={quant_p - unquant_p:+.4f}")
```

**Expected shape:**

- The `.ftz` file should be 10–100× smaller than the `.bin`, matching chapter 03's "typical results". With `cutoff=100_000` plus `retrain=True`, test accuracy should sit within ~1 % of the unquantised number on AG News.
- If your accuracy drop is unusually large, try raising `cutoff` or disabling `retrain=False` to isolate the pruning effect from the fine-tune-on-top effect.

**Checkpoint:** record the shrink factor and the accuracy delta. State one deployment scenario from chapter 03 ("Edge / on-device inference") where this size reduction is the whole reason to pick fastText.

## What to hand in

A one-page note containing:

1. The baseline `test_P@1` and model size from **Step 1**.
2. The two clean / noisy test pairs from **Step 2**, with the one input domain where char n-grams earned their keep.
3. The winning (`lr`, `epoch`) from **Step 3** and the validation macro-F1 you picked on.
4. A one-line reason multi-label needs `loss="ova"` rather than `loss="softmax"`, from **Step 4**.
5. The quantisation shrink factor and accuracy delta from **Step 6**.

## Where to go next

- To put fastText next to a TF-IDF + logreg baseline and a fine-tuned encoder on the same dataset, work through [`exercise-01`](../exercises/exercise-01-baseline-bake-off-logreg-fasttext-encoder.md).
- The multi-label and hierarchical task shapes have their own dedicated exercise in [`exercise-02`](../exercises/exercise-02-multi-label-and-hierarchical-classification.md).
- Language identification is the biggest shipped fastText deployment in the curriculum — mod-102 chapter 09 covers `lid.176.bin` end-to-end.
