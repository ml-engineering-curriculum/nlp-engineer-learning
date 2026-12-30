# Quiz 01 · Text Classification End-to-End

Covers chapters 01-08 of this module. Twelve multiple-choice questions, one answer per question. Answers and short explanations are at the bottom.

**Suggested time:** 20 minutes.
**Prerequisites:** Chapters 01-08.

---

## Questions

### 1. Picking the right rung of the ladder

A product team needs a classifier over 50 internal legal-citation categories. They have ~300 labelled examples per class, the discriminative signal is literal citation-token matches, interpretability is a compliance requirement, and the serving budget is under 5 ms on CPU. Based on chapter 01's ladder, what is the right first rung?

- A. Zero-shot an LLM with a strong prompt; retry on failure.
- B. TF-IDF plus logistic regression (or linear SVM), with class coefficients kept as the explanation surface.
- C. Fine-tune `microsoft/deberta-v3-large` and serve it on GPU.
- D. Fine-tune `xlm-roberta-large` to get multilingual coverage "for free".

### 2. When `HashingVectorizer` is the right choice

Under which situation does chapter 02 specifically recommend `HashingVectorizer` instead of `TfidfVectorizer`?

- A. When you need the best possible F1 on a small in-memory corpus and plan to inspect model coefficients by feature name.
- B. When you want calibrated probabilities out of the box.
- C. When training must be out-of-core or distributed over data you never fully materialise — `HashingVectorizer` avoids vocabulary storage, at the cost of hash-collision noise and losing the "feature name" view of coefficients.
- D. When you want `norm="l2"` document vectors — only `HashingVectorizer` supports it.

### 3. `LinearSVC` and probabilities

A teammate wants to ship a linear SVM but a downstream service reads `predict_proba`. Based on chapter 02, which path is correct?

- A. `LinearSVC` emits well-calibrated probabilities by default; use it directly.
- B. Wrap the `LinearSVC` in `CalibratedClassifierCV` (Platt or isotonic) when you need probabilities; prefer `LogisticRegression` when calibrated probabilities out of the box are a hard requirement.
- C. Scale `LinearSVC`'s decision-function output through `softmax` — that is a valid probability.
- D. `LinearSVC` cannot be used in production because it does not expose a `predict_proba` method.

### 4. What a fastText supervised model actually computes

Based on chapter 03, which description matches how fastText classifies a document?

- A. A transformer attends over token positions and emits a `[CLS]` vector classified by a linear head.
- B. Each word is represented as the sum of its own vector and its character n-gram vectors; the document vector is the average of its word vectors; a single linear + softmax layer maps that document vector to `K` classes, with the whole stack trained jointly by cross-entropy.
- C. A bidirectional LSTM runs over BPE tokens and the final hidden state is classified.
- D. A character-level CNN produces embeddings that feed a random forest.

### 5. fastText loss for multi-label

Your fastText training file has lines like `__label__toxic __label__insult he is a total idiot` — each document can carry any subset of the label set. Which `loss=` setting does chapter 03 recommend?

- A. `loss="softmax"` — forces the model to pick exactly one label, which is what you want.
- B. `loss="hs"` — hierarchical softmax is always the best option.
- C. `loss="ova"` — one-vs-all, `K` independent sigmoids on the same shared representation; the native multi-label setting.
- D. `loss="ns"` — negative sampling is fastText's default supervised classifier.

### 6. Encoder fine-tune defaults

You are starting a fine-tune of `microsoft/deberta-v3-base` for a 4-class classification problem. Which set of hyperparameters matches chapter 04's "middle of the road" recipe?

- A. `learning_rate=5e-4`, `num_train_epochs=20`, no warmup, `weight_decay=0`.
- B. `learning_rate=2e-5`, `num_train_epochs=3`, `warmup_ratio=0.06`, `weight_decay=0.01`, mixed precision, default pooling, `load_best_model_at_end=True`.
- C. `learning_rate=1e-3`, `num_train_epochs=10`, cosine schedule with no warmup, `weight_decay=0.1`, fp32 only.
- D. `learning_rate=1e-6`, `num_train_epochs=1`, no scheduler, batch size 2 with no gradient accumulation.

### 7. The "silent" hyperparameter that explains unexpected results

A bigger encoder gives you +2 macro-F1 on a long-review task compared to your base model. Before celebrating, chapter 04 tells you to check:

- A. The attention-dropout rate.
- B. The random seed — anything inside 1 F1 point is noise, so 2 F1 is a real improvement.
- C. The truncation rate on the training set (`sum(len(ids) > max_length) / N`); if it's more than a few percent you are silently dropping signal, and the apparent gain may be a bigger `max_length` in disguise, not the bigger model.
- D. The Hugging Face `transformers` version.

### 8. The multi-label softmax bug

A colleague trained a multi-label toxicity classifier by `argmax`-ing the multi-hot labels and passing them to `CrossEntropyLoss`. Which symptom does chapter 05 predict at inference, and what is the fix?

- A. The model emits random labels; fix with gradient clipping.
- B. Every prediction has exactly one label, because softmax forces class probabilities to sum to 1 — the shared-encoder + `K` independent sigmoids (`BCEWithLogitsLoss`, or `problem_type="multi_label_classification"` in Hugging Face) is the correct head and loss.
- C. Loss diverges in the first epoch; fix with a lower learning rate.
- D. The model achieves near-perfect accuracy; nothing is wrong.

### 9. Why flat F1 is the wrong metric for hierarchical tasks

You train a flat classifier over 130 leaf categories of a two-level product taxonomy and report macro-F1 over leaves. Chapter 05 says this reporting is inadequate because:

- A. Macro-F1 cannot be computed on taxonomies.
- B. Under flat F1, predicting a sibling of the true leaf counts the same as predicting an unrelated leaf, which erases the "close miss vs. wrong subtree" distinction; the chapter requires at least one hierarchy-aware metric (e.g., Kiritchenko et al.'s hierarchical precision/recall/F1 over ancestor sets, or a consistency rate) alongside flat F1.
- C. Flat macro-F1 always overestimates performance on taxonomies.
- D. You should always use micro-F1 on hierarchical tasks.

### 10. Diagnosing imbalance, in order

At `p > 0.5` the minority class has *zero* predicted positives — precision is undefined, recall is zero. Chapter 06 orders the fixes. Which lever should you reach for first?

- A. Retrain with a much larger encoder — capacity is the problem.
- B. Apply class weights in the loss (`class_weight="balanced"` for logreg, `pos_weight` for BCE, or a weighted `CrossEntropyLoss` for multi-class); the chapter calls this the cheapest fix, no data change, one line of code.
- C. Jump straight to focal loss with `γ = 2`.
- D. Run SMOTE on the raw TF-IDF vectors.

### 11. Temperature scaling and threshold order

A colleague tunes the decision threshold on raw (uncalibrated) probabilities, then runs temperature scaling afterwards to "clean the numbers up". What does chapter 07 say is wrong with this order, and what guarantee does temperature scaling preserve?

- A. Nothing is wrong — calibration and thresholding are independent.
- B. Calibration transforms the probability scale, so the previously-chosen threshold is now wrong. The correct order is: fine-tune → calibrate on a held-out split → tune the threshold on a different held-out split → evaluate on a fresh test set. Temperature scaling divides logits by a positive scalar, which is monotonic, so it preserves rank order — accuracy, AUROC, and AUPRC cannot change.
- C. Calibration always breaks AUROC, so you must threshold-tune first.
- D. Temperature scaling is only valid for binary classifiers, so the order is irrelevant.

### 12. Language-aware sampling for multilingual fine-tuning

You are fine-tuning XLM-R on data that is ~90 % English and the remaining 10 % is spread across several lower-resource languages. Chapter 08 recommends temperature-scaled language sampling `q_l ∝ p_l^α`. Which `α` matches the Conneau et al. 2020 pretraining-time recipe the chapter points at, and why?

- A. `α = 1.0` — proportional sampling; the natural data distribution is already right.
- B. `α = 0.0` — uniform across languages; every language should be sampled equally regardless of size.
- C. `α ≈ 0.3` — smooths the high-resource language's dominance without collapsing to uniform, which is what XLM-R's own pretraining uses. Combine it with class weighting for label imbalance *within* each language, and always report per-language metrics (mean *and* min across languages).
- D. There is no recommended `α`; pick whatever is largest that still fits in GPU memory.

---

## Answer key

1. **B.** Chapter 01, "The ladder, and why you climb it in order": literal-token-match signal, interpretability as a shipping requirement, and sub-5 ms CPU latency are exactly the rung-1 (TF-IDF + linear) conditions the chapter enumerates under "When tf-idf + linear beats fine-tuning" in chapter 02. The ladder's rule is to measure the cheaper rung before escalating.
2. **C.** Chapter 02, "`HashingVectorizer` — feature hashing for streaming and distributed training": `TfidfVectorizer` has to build a vocabulary and hold it in memory, which blocks streaming. `HashingVectorizer` hashes tokens to indices in `[0, n_features)`, trading a fraction of an F1 point in hash collisions (at `n_features ≥ 2**18`) and the "feature name" view for the ability to train out-of-core.
3. **B.** Chapter 02, "Linear SVM: hinge loss, when it beats log loss": `LinearSVC` does not produce probabilities; wrap it in `CalibratedClassifierCV` (Platt scaling or isotonic) if you need `predict_proba`, and prefer `LogisticRegression` when calibrated probabilities out of the box are a requirement.
4. **B.** Chapter 03, "Architecture, in one paragraph": each word vector is its own vector plus its character n-gram vectors (`minn..maxn`), the document vector is the mean of word vectors, and a single linear + softmax layer is trained jointly with the embeddings by cross-entropy. There is no transformer, no RNN, no random forest.
5. **C.** Chapter 03, "Multi-label with fastText: `loss=\"ova\"`": multi-label problems need `K` independent sigmoids, not a competing softmax; `loss="ova"` is the native setting and uses a per-label threshold at prediction time. `loss="hs"` is hierarchical softmax for large single-label sets.
6. **B.** Chapter 04, "The minimum viable fine-tune" and "The hyperparameters that actually matter": LR `2e-5` (within the `1e-5`–`5e-5` band), 3 epochs, `warmup_ratio=0.06` (RoBERTa recipe), `weight_decay=0.01`, mixed precision, default pooling, `load_best_model_at_end=True` — this is the chapter's defensible baseline before you sweep LR.
7. **C.** Chapter 04, "Sequence-length budget: the classification-specific concerns": log the truncation rate; if it exceeds a few percent, you are silently dropping signal and any gain from a bigger model may really be a bigger `max_length` in disguise. The chapter lists this alongside effective batch size as one of the two "silent" hyperparameters that most often explain unexpected results.
8. **B.** Chapter 05, "Multi-label classification" and "The mistake": softmax forces the probabilities over `K` classes to sum to 1, so predictions are always exactly one label — one of the most common silent bugs in text classification. The fix is `BCEWithLogitsLoss` with `K` independent sigmoids (`problem_type="multi_label_classification"` in Hugging Face), with float labels of shape `(batch, K)`.
9. **B.** Chapter 05, "Metrics for hierarchical tasks": plain flat F1 over leaves under-counts the structure — a sibling miss and an unrelated-subtree miss are both just "wrong". The chapter requires a hierarchy-aware metric such as Kiritchenko, Matwin, Nock & Famili's precision/recall/F1 over ancestor sets (generalised by Kosmopoulos et al. 2015) or a consistency rate, reported alongside flat F1.
10. **B.** Chapter 06, "The three levers, in the order to try them" and "Diagnosis-driven order of operations": when minority-class precision is undefined because the model emits zero positives, the loss surface has collapsed to trivial. Lever 1 — class weights in the loss — is the cheapest first swing (one line of code, no data change). Focal loss is reserved for extreme imbalance with many easy majority examples; threshold tuning is lever 4 and most useful when precision is high but recall is low (the model *does* predict positives sometimes but conservatively).
11. **B.** Chapter 07, "Calibration then threshold: the correct order" and "Temperature scaling: the single-parameter fix": the correct order is fine-tune → calibrate on a held-out split → tune the threshold on another held-out split → evaluate on a fresh test set. Temperature scaling divides logits by a positive scalar `T`, which is monotonic; rank order (and therefore accuracy, AUROC, and AUPRC) is preserved — that is the chapter's "killer feature" because you cannot make the model worse on any ranking metric.
12. **C.** Chapter 08, "Language-aware sampling: the training-data lever": `q_l = p_l^α / Σ p_l'^α` with `α ≈ 0.3` is the Conneau et al. 2020 pretraining recipe the chapter recommends inheriting for fine-tuning. `α = 1.0` lets the majority language dominate; `α = 0.0` lets minority-language noise dominate. The chapter also insists on combining language sampling with chapter 06's class weighting (for label imbalance within each language) and on reporting per-language metrics — especially `min` across languages, the "worst-user experience" number.
