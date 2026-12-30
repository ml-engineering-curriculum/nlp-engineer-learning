# Lab 03 · Imbalance Lever Shootout

**Duration:** ~75 minutes.
**Prerequisites:**

- Chapter [06](../06-class-imbalance-weighting-sampling-and-focal-loss.md).
- Chapter [07](../07-calibration-and-threshold-tuning.md) (threshold-tuning section).
- Python 3.10+.
- `pip install "scikit-learn>=1.3" "datasets>=2.14" "torch>=2.2" numpy`.
- No GPU needed — the PyTorch step uses a tiny binary head over TF-IDF features.

## Objective

Chapter 06 lists four levers for class imbalance in a specific order: class weights, resampling, focal loss, threshold tuning. Each is advertised to move a different diagnostic number; the chapter also warns about failure modes for each. In this lab you observe, on *one* imbalanced binary dataset, what each lever actually moves:

- Make an ordinary balanced dataset heavily imbalanced on purpose (~1:30 positive:negative).
- Train the plain-cross-entropy baseline and observe the majority-class collapse that chapter 06 opens with.
- Apply each lever in turn (class weights → class-balanced sampling → focal loss → threshold tuning) and record what moved and what did not.

Unlike [`exercise-03`](../exercises/exercise-03-calibration-and-threshold-tuning.md), which walks the full calibration-plus-threshold pipeline end-to-end with reliability diagrams and a cost matrix, this lab stays on the imbalance side and treats threshold tuning only as the fourth lever from chapter 06.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "scikit-learn>=1.3" "datasets>=2.14" "torch>=2.2" numpy
```

Create a working file `imbalance_safari.py`:

```python
import numpy as np, torch
import torch.nn.functional as F
from collections import Counter
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_recall_curve, average_precision_score, balanced_accuracy_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
torch.manual_seed(0)

ds = load_dataset("imdb")           # balanced binary sentiment: label 0/1
X_all = [r["text"] for r in ds["train"]] + [r["text"] for r in ds["test"]]
y_all = np.array([r["label"] for r in ds["train"]] + [r["label"] for r in ds["test"]])
print(f"loaded imdb: {len(X_all)} docs, class counts = {Counter(y_all.tolist())}")
```

Now deliberately imbalance it — chapter 06's whole premise is that real distributions are power-law, so we synthesise that here:

```python
POS = (y_all == 1)
neg_idx = np.where(~POS)[0]
pos_idx = np.where(POS)[0]
keep_pos = rng.choice(pos_idx, size=len(neg_idx) // 30, replace=False)   # ~1:30 ratio
keep = np.concatenate([neg_idx, keep_pos])
rng.shuffle(keep)

X = [X_all[i] for i in keep]; y = y_all[keep]
X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2,
                                              random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.1,
                                                  random_state=42, stratify=y_tv)
print(f"train={len(y_train)}  val={len(y_val)}  test={len(y_test)}")
print(f"train class counts = {Counter(y_train.tolist())}")
```

`y == 1` is the minority class. Chapter 06 says never resample the *eval* sets — we only touch training, and `X_val` / `X_test` remain at the ~1:30 ratio throughout.

Share a single TF-IDF vectoriser across all levers so the only thing that changes is the loss / sampling / threshold:

```python
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                      sublinear_tf=True, norm="l2", lowercase=True)
Xtr = vec.fit_transform(X_train)
Xv  = vec.transform(X_val)
Xte = vec.transform(X_test)
print(f"feature space: {Xtr.shape[1]} features")
```

A reporting helper chapter 06 would endorse — never report accuracy alone under imbalance:

```python
def report(label, y_true, y_pred, y_proba=None):
    minority = 1
    report_dict = {
        "label":        label,
        "macro_F1":     f1_score(y_true, y_pred, average="macro"),
        "minority_F1":  f1_score(y_true, y_pred, pos_label=minority),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc":          matthews_corrcoef(y_true, y_pred),
    }
    if y_proba is not None:
        report_dict["auprc"] = average_precision_score(y_true, y_proba)
    print(f"  {label:38s} " + "  ".join(f"{k}={v:.4f}" for k, v in
                                        report_dict.items() if k != "label"))
    cm = confusion_matrix(y_true, y_pred)
    print(f"    confusion matrix [tn fp; fn tp] = [{cm[0,0]} {cm[0,1]}; {cm[1,0]} {cm[1,1]}]")
```

## Steps

### Step 1 — Diagnose first (chapter 06)

Chapter 06 opens with the diagnostic ritual: training class-distribution histogram, per-class F1 and support from `classification_report`, a confusion matrix, and the base-rate baseline.

```python
print("\nStep 1 — baseline (plain cross-entropy, no imbalance handling)")
clf = LogisticRegression(solver="saga", penalty="l2", C=1.0, max_iter=200,
                         class_weight=None, n_jobs=-1)
clf.fit(Xtr, y_train)
y_pred_val = clf.predict(Xv)
y_proba_val = clf.predict_proba(Xv)[:, 1]
report("baseline (val)", y_val, y_pred_val, y_proba_val)

# Base-rate baseline: always predict majority (class 0)
y_majority = np.zeros_like(y_val)
report("always-majority (val)", y_val, y_majority)
```

**Expected shape (chapter 06 opening):**

- The baseline minority-class F1 is low — often `0.0`–`0.3` — because the loss surface rewards predicting the majority class at `p > 0.5`.
- Confusion matrix: a tall `tn` number, a tiny or zero `tp`. The `fn` column dominates — the model misses almost every positive.
- The `always-majority` baseline matches the baseline's accuracy to within a few percent. Chapter 06: "A model that beats accuracy but not per-class F1 is not doing useful work."

**Checkpoint:** state in one line which side of chapter 06's diagnostic tree you are on: *zero predicted positives → lever 1* or *high-precision-low-recall → lever 4*.

### Step 2 — Lever 1: class weights in the loss (chapter 06)

Cheapest first swing. `class_weight="balanced"` rescales per-class weights to `n / (K · n_k)`:

```python
print("\nStep 2 — lever 1: class_weight='balanced'")
clf_cw = LogisticRegression(solver="saga", penalty="l2", C=1.0, max_iter=200,
                            class_weight="balanced", n_jobs=-1)
clf_cw.fit(Xtr, y_train)
y_pred_val_cw  = clf_cw.predict(Xv)
y_proba_val_cw = clf_cw.predict_proba(Xv)[:, 1]
report("class_weight=balanced (val)", y_val, y_pred_val_cw, y_proba_val_cw)
```

**Expected shape:**

- Minority recall jumps dramatically; minority precision drops; minority-F1 should land well above the baseline. Macro-F1 improves because the minority column pulls the arithmetic mean up.
- Accuracy may *fall* — fewer majority examples are predicted correctly in exchange for more minority recall. Chapter 06: "Never report accuracy alone on an imbalanced problem."
- Balanced accuracy and MCC are the numbers that track the real change.

**Checkpoint:** compare your baseline and class-weighted rows. Chapter 06's warning: "The model got worse after I added class weights" happens if you inflate weights past where the model can generalise. If balanced weights help, stop here before trying more aggressive ones.

### Step 3 — Lever 2: class-balanced sampling (chapter 06)

Change the empirical distribution the model sees. Chapter 06 recommends `WeightedRandomSampler` with weights `1 / class_counts[y]`. `sklearn.LogisticRegression` is not a stochastic-gradient learner with a DataLoader, so simulate the same mechanism by resampling the training set once with those weights:

```python
print("\nStep 3 — lever 2: class-balanced sampling")
class_counts = np.bincount(y_train)
sample_weights = 1.0 / class_counts[y_train]
sample_weights = sample_weights / sample_weights.sum()          # normalise to probs
resample_idx = rng.choice(len(y_train), size=len(y_train),
                          p=sample_weights, replace=True)
Xtr_bal = Xtr[resample_idx]
y_bal   = y_train[resample_idx]
print(f"  resampled class counts = {Counter(y_bal.tolist())}")

clf_bal = LogisticRegression(solver="saga", penalty="l2", C=1.0, max_iter=200,
                             class_weight=None, n_jobs=-1)
clf_bal.fit(Xtr_bal, y_bal)
y_proba_val_bal = clf_bal.predict_proba(Xv)[:, 1]
report("balanced-sampling (val)", y_val, clf_bal.predict(Xv), y_proba_val_bal)
```

**Expected shape:**

- Metrics in the same neighbourhood as Lever 1 — class weights and class-balanced sampling are *very close cousins* on a convex loss. Chapter 06 lists them as separate levers because they generalise differently to deep models (where sampling schedules interact with momentum / batchnorm) but on linear models they often land within noise.
- If one is clearly better, it is usually sampling: resampling occasionally sees the same minority example multiple times per epoch, which is a soft form of data augmentation on the weight space.

**Checkpoint:** record the Lever 1 and Lever 2 rows side by side. If they tie on validation macro-F1 within ~0.5 points, chapter 06's order of operations says you can stop here; focal loss is lever 3 and buys the most when imbalance is extreme and many majority examples are easy.

### Step 4 — Lever 3: focal loss (chapter 06)

Focal loss is a PyTorch-side change: we fit a small binary logistic regression head on top of the TF-IDF features so chapter 06's focal-loss snippet applies directly. This head is deliberately tiny — we are not training an encoder; we are isolating the loss function from every other variable.

```python
print("\nStep 4 — lever 3: focal loss (binary)")

Xtr_t = torch.tensor(Xtr.toarray(),  dtype=torch.float32)
Xv_t  = torch.tensor(Xv.toarray(),   dtype=torch.float32)
ytr_t = torch.tensor(y_train,         dtype=torch.float32)
yv_t  = torch.tensor(y_val,           dtype=torch.float32)

def binary_focal_loss(logits, targets, gamma=2.0, alpha=None):
    # Multi-class snippet from chapter 06, adapted for the sigmoid case.
    p   = torch.sigmoid(logits)
    pt  = torch.where(targets == 1, p, 1 - p)
    log_pt = torch.log(pt.clamp_min(1e-9))
    w = (1 - pt) ** gamma
    if alpha is not None:
        at = torch.where(targets == 1, alpha[1], alpha[0])
        w = at * w
    return -(w * log_pt).mean()

def train_head(loss_fn, epochs=40, lr=0.5):
    head = torch.nn.Linear(Xtr_t.shape[1], 1)
    optim = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(epochs):
        logits = head(Xtr_t).squeeze(-1)
        loss = loss_fn(logits, ytr_t)
        optim.zero_grad(); loss.backward(); optim.step()
    with torch.no_grad():
        return head, torch.sigmoid(head(Xv_t).squeeze(-1)).numpy()

for gamma in [0.0, 1.0, 2.0]:     # gamma=0 recovers BCE — chapter 06's ablation
    _, probs = train_head(lambda logits, t, g=gamma:
                          binary_focal_loss(logits, t, gamma=g))
    preds = (probs >= 0.5).astype(int)
    report(f"focal gamma={gamma} (val)", y_val, preds, probs)
```

**Expected shape:**

- `gamma=0` recovers plain BCE — this is chapter 06's recommended ablation. Its numbers should resemble the Step 1 baseline modulo optimiser differences.
- `gamma=1` and `gamma=2` down-weight easy negatives (chapter 06: "down-weight examples the model already classifies confidently") and reallocate gradient signal to hard positives. On a ~1:30 imbalance this is in the "extreme imbalance" band the chapter targets, so you often see minority F1 move up.
- Chapter 06 warns that focal loss *worsens calibration*. The sigmoid outputs are no longer "true" `P(y=1|x)`; reliability diagrams would show the shift. In this lab we are measuring minority F1, not calibration — chapter 07 is the right place for the calibration check.

**Checkpoint:** record the three `gamma` rows. Note whether the `gamma=0` row lines up with your Step 1 baseline within noise. Chapter 06: "Focal loss shines when imbalance is extreme and many majority-class examples are easy; on moderate imbalance, plain CE with class weights is often equivalent."

### Step 5 — Lever 4: threshold tuning on the validation PR curve (chapter 06, chapter 07)

Chapter 06 calls out threshold tuning as "often the cheapest and most powerful fix" — move the decision threshold toward `argmax_τ F1_minority(τ)` on the validation set. Use the Step 2 class-weighted model's validation probabilities (any reasonable model will do; the point is the lever, not which model you ran it on):

```python
print("\nStep 5 — lever 4: F1-optimal threshold on validation")
p, r, thr = precision_recall_curve(y_val, y_proba_val_cw, pos_label=1)
f1_curve = 2 * p * r / (p + r + 1e-9)
best_idx = int(np.argmax(f1_curve[:-1]))            # thr has length len(p) - 1
best_thr = float(thr[best_idx])
print(f"  F1-optimal threshold on val: {best_thr:.4f}  "
      f"(precision={p[best_idx]:.3f}, recall={r[best_idx]:.3f})")

# Apply it on the test set.
y_proba_test_cw = clf_cw.predict_proba(Xte)[:, 1]
y_pred_test_default  = (y_proba_test_cw >= 0.5).astype(int)
y_pred_test_tuned    = (y_proba_test_cw >= best_thr).astype(int)
print("\n  TEST SET:")
report("class_weight+tau=0.5  (test)", y_test, y_pred_test_default, y_proba_test_cw)
report(f"class_weight+tau={best_thr:.3f} (test)", y_test, y_pred_test_tuned, y_proba_test_cw)
```

**Expected shape:**

- The tuned threshold is usually *below* 0.5 — chapter 06's framing is that an imbalanced-base-rate model ends up needing a lower threshold to catch the minority class.
- Minority-F1 moves up at the tuned threshold; macro-F1 and MCC usually follow. AUPRC is identical across thresholds because it is threshold-independent — chapter 07 lists it as the "right choice for imbalanced binary problems".
- Precision drops at the tuned threshold. Chapter 07: "Report both precision and recall at the chosen threshold — not just the F1 achievable."

**Checkpoint:** compare "class_weight+tau=0.5" to "class_weight+tau=<tuned>" on the test set. Chapter 06's rule-of-thumb — "threshold tuning gives you a `p > τ` that recovers the majority of the 'we're missing minority instances' complaint at zero training cost" — is exactly this row delta. Note whether it is bigger or smaller than the Step 2 → Step 1 delta (adding class weights in the first place).

### Step 6 — Compile the shootout table

Collect the validation numbers from Steps 1–5 into one table so the lever ranking is visible at a glance:

```python
print("\nStep 6 — shootout summary (validation set)")
for name, y_pred_fn, probs in [
    ("baseline (CE, tau=0.5)",         clf.predict,                   clf.predict_proba(Xv)[:, 1]),
    ("class_weight=balanced",          clf_cw.predict,                y_proba_val_cw),
    ("balanced-sampling",              clf_bal.predict,               y_proba_val_bal),
    # focal rows already printed in Step 4; add if you cached them
]:
    preds = y_pred_fn(Xv)
    report(name, y_val, preds, probs)
```

**Expected shape:** each lever earns its own row. Chapter 06's ordered toolbox — diagnose, then lever 1, lever 2, lever 3, lever 4 — reflects what you just measured: class weights almost always beat baseline on an imbalanced binary problem; sampling is a close cousin; focal loss moves tail-F1 on top when imbalance is extreme and easy negatives dominate; threshold tuning on validation recovers much of the complaint at zero training cost.

## What to hand in

A one-page note containing:

1. The baseline minority-class F1 and confusion matrix from **Step 1**, plus the always-majority baseline.
2. The class-weighted row from **Step 2** and one sentence on whether accuracy went up or down.
3. The focal-loss `gamma` sweep rows from **Step 4** and one sentence on whether the `gamma=0` ablation matched the Step 1 baseline within noise.
4. The two threshold rows on the test set from **Step 5** (default `0.5` vs. the F1-optimal threshold). State in one line which lever moved the minority F1 most on your run.

## Where to go next

- The probabilities you emitted at Step 4 are no longer true `P(y=1|x)` (chapter 06 explicitly flags that focal loss worsens calibration). [`exercise-03`](../exercises/exercise-03-calibration-and-threshold-tuning.md) picks up from here with reliability diagrams, temperature scaling, and cost-sensitive threshold tuning on top of the imbalance-aware model.
- If you want to retry this shootout on a fine-tuned encoder rather than a linear head, chapter 06's `WeightedTrainer` subclass in the "class weights" section is the drop-in starting point.
- Chapter 08's multilingual story adds language sampling as a *fifth* lever on top of the four here — chapter 08 explicitly notes that class weighting applies per-language and must be combined with the language-sampling exponent.
