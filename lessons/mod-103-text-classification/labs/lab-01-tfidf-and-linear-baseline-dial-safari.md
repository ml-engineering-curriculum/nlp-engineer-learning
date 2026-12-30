# Lab 01 · TF-IDF and Linear-Baseline Dial Safari

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapter [02](../02-tfidf-logistic-regression-and-linear-svm-baselines.md).
- Python 3.10+.
- `pip install "scikit-learn>=1.3" "datasets>=2.14" numpy`.
- No GPU needed. The `ag_news` dataset is ~30 MB.

## Objective

Chapter 02 names several preprocessing and vectoriser dials and claims some of them move the F1 number and others don't. In this lab you *measure* that claim on one dataset, so you can walk into your next project with a prior for which dials to touch first:

- Compare `CountVectorizer`, `TfidfVectorizer`, and `HashingVectorizer` on the same model.
- Ablate `ngram_range`, `min_df` / `max_df`, `sublinear_tf`, and character n-grams.
- Watch `LogisticRegression` vs. a Platt-scaled `LinearSVC` on the same features.
- Use the top-coefficient interpretability view as a dataset sanity check.

Unlike [`exercise-01`](../exercises/exercise-01-baseline-bake-off-logreg-fasttext-encoder.md), which asks you to *build and compare three rungs of the ladder* end-to-end, this lab stays on the linear rung and measures the dials inside it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "scikit-learn>=1.3" "datasets>=2.14" numpy
```

Create a working file `tfidf_safari.py`:

```python
import time
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import (
    CountVectorizer, TfidfVectorizer, HashingVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

ds = load_dataset("ag_news")
X_trainval = [r["text"] for r in ds["train"]]
y_trainval = np.array([r["label"] for r in ds["train"]])
X_test  = [r["text"] for r in ds["test"]]
y_test  = np.array([r["label"] for r in ds["test"]])

# Carve a 10% validation split out of train with a fixed seed.
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.1, random_state=42, stratify=y_trainval,
)
print(f"train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")
```

A small helper to train, time, and score a pipeline:

```python
def fit_and_score(pipe, label):
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_s = time.perf_counter() - t0
    val_f1 = f1_score(y_val,  pipe.predict(X_val),  average="macro")
    test_f1 = f1_score(y_test, pipe.predict(X_test), average="macro")
    print(f"  {label:38s} train={train_s:6.2f}s  val_macroF1={val_f1:.4f}  test_macroF1={test_f1:.4f}")
    return val_f1, test_f1
```

Everything below plugs into this helper. Record the printed line for each run — that is your lab notebook.

## Steps

### Step 1 — Vectoriser baseline (chapter 02)

Chapter 02 lists three vectorisers and claims different sweet spots. Fit each with the *same* downstream classifier so the only thing that varies is the feature construction:

```python
clf_kw = dict(solver="saga", penalty="l2", C=1.0, max_iter=200,
              class_weight="balanced", n_jobs=-1)

configs = [
    ("CountVectorizer   bigrams",
     CountVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                     lowercase=True)),
    ("TfidfVectorizer   bigrams sublinear",
     TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                     sublinear_tf=True, norm="l2", lowercase=True)),
    ("HashingVectorizer 2**20 bigrams l2",
     HashingVectorizer(n_features=2**20, alternate_sign=True,
                       norm="l2", ngram_range=(1, 2), lowercase=True)),
]

print("\nStep 1 — vectoriser comparison")
for name, vec in configs:
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(**clf_kw))])
    fit_and_score(pipe, name)
```

**Expected shape (numbers depend on your CPU, but the ordering is what matters):**

- `TfidfVectorizer` with `sublinear_tf=True` and `norm="l2"` typically edges out plain counts by a small but consistent amount — this is chapter 02's "`sublinear_tf` dampens frequent-term explosion" claim in practice.
- `HashingVectorizer` lands within a fraction of an F1 point of the TF-IDF model at `n_features=2**20` on AG News. Hash collisions cost you very little here — chapter 02's claim that the trade-off is the "feature name" view and streaming, not accuracy, holds.
- `CountVectorizer` is usually slightly behind the TF-IDF variant at the same `ngram_range`, because class-discriminative weighting is not happening.

**Checkpoint:** state in one line when you would reach for `HashingVectorizer` in production. Chapter 02 has the answer — the out-of-core / distributed-training case where you don't want to carry a vocabulary.

### Step 2 — `ngram_range` and the phrase-signal claim (chapter 02)

Chapter 02 says `ngram_range=(1, 2)` typically beats unigrams by 1–3 F1 points on tasks where phrase-level signals matter. Ablate on the TF-IDF path:

```python
print("\nStep 2 — ngram_range ablation (TF-IDF + logreg)")
for ng in [(1, 1), (1, 2), (1, 3)]:
    vec = TfidfVectorizer(ngram_range=ng, min_df=2, max_df=0.95,
                          sublinear_tf=True, norm="l2", lowercase=True)
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(**clf_kw))])
    fit_and_score(pipe, f"ngram_range={ng}")
```

**Expected shape:**

- `(1, 2)` is typically the best, matching the chapter's claim.
- `(1, 3)` buys little and costs training time; often *below* `(1, 2)` because of overfitting plus a far larger feature matrix.

**Checkpoint:** record which `ngram_range` wins on validation macro-F1. Is the delta `(1, 1)` → `(1, 2)` in the 1–3 F1-point band the chapter advertises?

### Step 3 — `min_df` / `max_df` are data-driven pruning (chapter 02)

Chapter 02's advice on stopwords is: skip hand-written lists, use `min_df` / `max_df` instead.

```python
print("\nStep 3 — min_df / max_df ablation (TF-IDF + logreg, ngrams=(1,2))")
for min_df, max_df in [(1, 1.0), (2, 0.95), (5, 0.9), (20, 0.8)]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_df=max_df,
                          sublinear_tf=True, norm="l2", lowercase=True)
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(**clf_kw))])
    fit_and_score(pipe, f"min_df={min_df}, max_df={max_df}")
```

**Expected shape:**

- `(2, 0.95)` is a reasonable default — removes hapax noise and the `the`/`and`/`of` tail.
- Very aggressive pruning (`min_df=20, max_df=0.8`) usually loses a bit of F1 because you've dropped useful rare class-indicator terms.

**Checkpoint:** the chapter's "stopwords carry sentiment and negation signal" warning applies most to sentiment / stance tasks. AG News is topic classification, where aggressive pruning hurts less than it would on a sentiment dataset. Note that difference in your write-up.

### Step 4 — Character n-grams for noisy or morphology-heavy text (chapter 02)

Chapter 02 claims character n-grams buy small but consistent gains on morphologically rich or noisy text. AG News is clean English news, so the gain will be modest — but the mechanism is the same.

Simulate noisy text with a tiny character-level corruption, then compare word n-grams vs. character n-grams on it:

```python
import random

random.seed(0)

def corrupt(s, p=0.05):
    # randomly duplicate / drop / swap neighbouring chars, ~5% rate
    out = []
    i = 0
    while i < len(s):
        r = random.random()
        if   r < p and i + 1 < len(s): out.append(s[i+1]); out.append(s[i]); i += 2
        elif r < 2*p:                   i += 1              # drop
        else:                            out.append(s[i]);   i += 1
    return "".join(out)

X_test_noisy = [corrupt(t) for t in X_test]

print("\nStep 4 — word vs. char n-grams on noisy test set")
vec_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                           sublinear_tf=True, norm="l2", lowercase=True,
                           analyzer="word")
vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                           min_df=2, sublinear_tf=True, norm="l2",
                           lowercase=True)

for name, vec in [("word (1,2)", vec_word), ("char_wb (3,5)", vec_char)]:
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(**clf_kw))])
    pipe.fit(X_train, y_train)
    f1_clean = f1_score(y_test,       pipe.predict(X_test),       average="macro")
    f1_noisy = f1_score(y_test,       pipe.predict(X_test_noisy), average="macro")
    print(f"  {name:14s}  clean_test_F1={f1_clean:.4f}  noisy_test_F1={f1_noisy:.4f}  "
          f"delta={f1_noisy - f1_clean:+.4f}")
```

**Expected shape:**

- Word n-grams drop more under corruption than `char_wb` n-grams. The chapter's claim is that character n-grams make the representation robust to typos and morphological variation — you've just reproduced it.
- On the *clean* AG News test set the two often tie; the advantage of character n-grams is in degraded inputs. That's the chapter's "small but consistent" framing.

**Checkpoint:** record both F1 pairs. Note which representation you would pick for a product whose input has social-media noise vs. a product reading edited editorial news.

### Step 5 — `LinearSVC` and `CalibratedClassifierCV` for probabilities (chapter 02)

Chapter 02 says `LinearSVC` slightly beats logistic regression on clean text benchmarks but does not emit probabilities — wrap it when a downstream service needs `predict_proba`:

```python
print("\nStep 5 — LinearSVC with Platt / isotonic wrappers")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                      sublinear_tf=True, norm="l2", lowercase=True)

svc_plain = LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=2000)
svc_sig   = CalibratedClassifierCV(svc_plain, method="sigmoid",  cv=3)
svc_iso   = CalibratedClassifierCV(svc_plain, method="isotonic", cv=3)

for name, clf in [("LinearSVC (no proba)",   svc_plain),
                  ("LinearSVC + Platt (sigmoid)", svc_sig),
                  ("LinearSVC + isotonic",   svc_iso),
                  ("LogisticRegression",     LogisticRegression(**clf_kw))]:
    pipe = Pipeline([("vec", vec), ("clf", clf)])
    fit_and_score(pipe, name)
```

**Expected shape:**

- `LinearSVC` alone trains faster than logistic regression and often hits within noise of it on F1.
- The Platt and isotonic wrappers add CV overhead (`cv=3`) but give you `predict_proba`. Accuracy is usually unchanged from plain `LinearSVC` because the wrappers only transform scores.
- `LogisticRegression` is typically within a fraction of an F1 point of the SVM wrappers on this dataset — chapter 02's "linear SVM slightly beats logreg on cleaned benchmarks" claim in action, but the delta is smaller than the seed-to-seed noise on real tasks.

**Checkpoint:** state which classifier you would ship if the downstream service reads `predict_proba`. The chapter has a specific recommendation.

### Step 6 — Model interpretation: the free advantage (chapter 02)

Pick the best-performing TF-IDF + logistic regression pipeline so far and inspect its top features per class:

```python
print("\nStep 6 — top features per class (TF-IDF + logreg, bigrams)")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                      sublinear_tf=True, norm="l2", lowercase=True)
clf = LogisticRegression(**clf_kw)
pipe = Pipeline([("vec", vec), ("clf", clf)])
pipe.fit(X_train, y_train)

feature_names = np.array(pipe.named_steps["vec"].get_feature_names_out())
coef = pipe.named_steps["clf"].coef_
label_names = ["World", "Sports", "Business", "Sci/Tech"]
for k, name in enumerate(label_names):
    top = feature_names[np.argsort(coef[k])[-15:][::-1]]
    print(f"  {name:10s}  top15: {', '.join(top)}")
```

**Expected shape:** `World` top features are country / conflict / politics words; `Sports` is dominated by sport names and team references; `Business` leans to companies and markets; `Sci/Tech` concentrates on "microsoft", "google", "software", etc. If any top-15 list crosses obviously into another category's vocabulary, that is a *label-taxonomy sanity check* in action — chapter 02's claim is that linear coefficients make this problem visible.

**Checkpoint:** scan the four top-15 lists. If you find a feature that "belongs" to the wrong class, write one sentence on whether it is (a) genuine ambiguity in the article, (b) a shared word across topics (e.g., "report"), or (c) a label-noise signal the dataset itself has.

## What to hand in

A one-page note containing:

1. The validation macro-F1 you recorded in **Step 1** for the three vectorisers. One sentence on when you'd reach for `HashingVectorizer`.
2. The `ngram_range` winner from **Step 2** and the macro-F1 delta between `(1, 1)` and the winner.
3. The clean vs. noisy test macro-F1 pair from **Step 4**, with one sentence on which input domain tips you toward `char_wb`.
4. The top-15 feature list for one class from **Step 6**, with one sentence on anything you'd flag as a taxonomy concern.

## Where to go next

- If you now want to see where this rung caps out, work through [`exercise-01`](../exercises/exercise-01-baseline-bake-off-logreg-fasttext-encoder.md), which puts TF-IDF + logreg next to fastText and a fine-tuned encoder on the same dataset.
- The imbalance side of linear baselines is covered in [`lab-03`](lab-03-imbalance-lever-shootout.md) — chapter 02's `class_weight="balanced"` is only one of four levers.
- Chapter 03 picks up where this rung caps out: morphology-heavy inputs and huge label sets. [`lab-02`](lab-02-fasttext-dial-and-quantisation-safari.md) is the companion safari.
