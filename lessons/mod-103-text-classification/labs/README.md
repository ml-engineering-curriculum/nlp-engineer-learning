# Labs for mod-103-text-classification (Text Classification End-to-End: Baselines, Encoders, and Calibration)

Guided, step-by-step hands-on sessions that pair with the module's chapters. Unlike the open-ended [exercises](../exercises/), labs walk you through numbered steps with expected output and checkpoints.

- [lab-01 · TF-IDF and Linear-Baseline Dial Safari](lab-01-tfidf-and-linear-baseline-dial-safari.md) — measure how `CountVectorizer` / `TfidfVectorizer` / `HashingVectorizer`, `ngram_range`, `min_df` / `max_df`, character n-grams, and `LinearSVC` vs. `LogisticRegression` each move macro-F1 on AG News; use top coefficients as a taxonomy sanity check. Pairs with chapter 02.
- [lab-02 · fastText Dial and Quantisation Safari](lab-02-fasttext-dial-and-quantisation-safari.md) — reproduce chapter 03's OOV / character-n-gram claim on a typo-injected test set, sweep `lr` and `epoch`, switch to `loss="ova"` for multi-label, and crush the model to `.ftz` with product quantisation. Pairs with chapter 03.
- [lab-03 · Imbalance Lever Shootout](lab-03-imbalance-lever-shootout.md) — on a deliberately imbalanced binary dataset, apply the four chapter-06 levers (class weights, class-balanced sampling, focal loss, threshold tuning) in order and record what each one moves. Pairs with chapter 06 and the threshold-tuning section of chapter 07.
