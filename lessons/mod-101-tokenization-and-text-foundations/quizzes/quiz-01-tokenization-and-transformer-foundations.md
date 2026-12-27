# Quiz 01 · Tokenization & Transformer Foundations

Covers chapters 01-08 of this module. Ten multiple-choice questions, one answer per question. Answers and short explanations are at the bottom.

**Suggested time:** 15 minutes.
**Prerequisites:** Chapters 01-08.

---

## Questions

### 1. Why fertility matters for attention cost

A tokenizer change doubles the average number of tokens produced for the same document (fertility goes from 1.2 to 2.4 tokens/word). In the long-context regime where the attention term dominates, what happens to the per-layer forward-pass attention cost?

- A. It stays the same — attention cost depends only on hidden size `d`.
- B. It roughly doubles, matching the increase in sequence length.
- C. It roughly quadruples, because attention is O(L² · d).
- D. It is halved, because tokens have become shorter.

### 2. What `Ġ` means in byte-level BPE

You inspect a GPT-2 vocabulary and see tokens like `Ġthe`, `Ġand`, `Ġworld`. Which statement is correct?

- A. `Ġ` marks a corrupted byte that failed the UTF-8 decode and should be filtered.
- B. `Ġ` is a continuation marker meaning "attach to the previous token with no space", analogous to BERT's `##`.
- C. `Ġ` is the printable Unicode image of byte `0x20` (space) under GPT-2's reversible byte-to-unicode bijection; the token encodes a leading space.
- D. `Ġ` is a SentencePiece artefact that leaked in from mBART training data.

### 3. Determinism of BPE segmentation

A teammate claims "sometimes BPE tokenises the same English word differently depending on surrounding context, for regularisation". Based on how BPE inference works, is this correct?

- A. Correct — BPE samples from the merge lattice, like Unigram LM.
- B. Correct — BPE re-estimates merges online at inference time.
- C. Incorrect — BPE inference is deterministic: it replays merges in learning order, so the same input word always yields the same tokens.
- D. Incorrect — BPE always falls back to character-level at inference.

### 4. WordPiece's merge criterion

Which statement about WordPiece training correctly contrasts it with BPE?

- A. WordPiece merges the most *frequent* adjacent pair; BPE merges the pair that maximises training-corpus likelihood.
- B. WordPiece merges the pair `(x, y)` that maximises `count(xy) / (count(x) · count(y))`; BPE merges the most frequent pair.
- C. Both WordPiece and BPE use identical merge criteria; they differ only in the special-token prefix.
- D. WordPiece uses Viterbi decoding during training; BPE uses EM.

### 5. Native sub-word regularisation

You want a tokenizer that can emit *different* segmentations of the same input during training, as a data-augmentation signal. Which of the three algorithms supports this natively (without a later workaround like BPE-dropout)?

- A. Character-level BPE.
- B. WordPiece.
- C. Byte-level BPE.
- D. Unigram LM (Kudo 2018), via sampling from its lattice of segmentations.

### 6. The role of `▁` in SentencePiece

In a SentencePiece vocabulary you see tokens `▁Hello`, `▁world`, `world`, `lo`. What does the leading `▁` encode?

- A. An out-of-vocabulary fallback — these tokens were replaced by a placeholder.
- B. A word-boundary marker: `▁` is SentencePiece's reversible stand-in for whitespace, so tokens with `▁` were word-initial in the original text.
- C. A byte-fallback shim: `▁` means the next byte could not be covered by the base vocabulary.
- D. A right-to-left bidi override used for Arabic and Hebrew.

### 7. `character_coverage` in SentencePiece

You are training a SentencePiece Unigram tokenizer on a corpus that mixes English, Japanese, and Chinese. What does the chapter recommend for `character_coverage`, and why?

- A. `1.0`, so every character in the corpus must be representable in the base vocabulary.
- B. `0.5`, to aggressively drop rare Han characters and shrink the model.
- C. `0.9995`, so ultra-rare glyphs can fall out of the base vocabulary without bloating it; the remaining tail is handled by byte-fallback if enabled.
- D. It should be left unset — SentencePiece infers it from the corpus automatically.

### 8. Code points vs. grapheme clusters

Which statement about `len("👨‍👩‍👧")` in Python and user-facing character counts is correct?

- A. `len(...)` returns 1 because Python iterates over grapheme clusters.
- B. `len(...)` returns 5 because the family emoji is a ZWJ sequence of three emoji code points plus two zero-width joiners; UAX #29 would group it into one grapheme cluster.
- C. `len(...)` returns 3 — one per visible person — because Python collapses ZWJ sequences.
- D. `len(...)` returns 0 because emoji are not Unicode characters.

### 9. NFC vs. NFKC for a tokenizer front door

Your tokenizer must treat `x²` (U+00B2) and `x2` as **the same** token for a scientific-search application. Which normalisation form do you apply at the pipeline's front door, and what is the trade-off?

- A. NFC — it decomposes superscript digits so `x²` becomes `x2`.
- B. NFD — decomposition makes superscripts drop their style.
- C. NFKC — compatibility composition maps superscript and other compatibility variants to their base characters, at the cost of losing typographic distinctions (e.g. `x²` and `x2` become indistinguishable).
- D. No normalisation — ICU will handle it transparently in the attention layer.

### 10. KV-cache memory and the point of GQA

A decoder-only 7B model is deployed with batch size 32 and 4096-token sequences in FP16. Doubling the batch size pushes the server into OOM even though the model weights fit comfortably. Which single change best reduces KV-cache memory at inference *without* retraining the model from scratch?

- A. Switch from FP16 to FP32 for the cache; precision reduces footprint.
- B. Disable the KV cache entirely and recompute K, V every step.
- C. Serve a model variant that uses grouped-query attention (GQA) or multi-query attention (MQA) — e.g. LLaMA-2 70B with 8 KV heads instead of 64 — which cuts the cache by `N_heads / N_kv_heads`.
- D. Reduce the hidden dimension `d` by half at inference by averaging head dimensions.

---

## Answer key

1. **C.** Attention cost in the long-context regime is `O(L² · d)` per layer (chapter 08 and chapter 01, invariant 3). Doubling `L` roughly quadruples that term.
2. **C.** Chapter 02 describes GPT-2's reversible byte-to-unicode bijection; `Ġ` is the printable image of byte `0x20`, so a leading space is part of the token.
3. **C.** Chapter 02 is explicit: BPE inference is deterministic — "the same word always produces the same tokens, in every context." Regularisation in BPE requires BPE-dropout as a later workaround.
4. **B.** Chapter 03 gives the score `count(xy) / (count(x) · count(y))` for WordPiece, contrasting it with BPE's pure frequency criterion.
5. **D.** Chapter 03's "Sub-word regularisation" section: Unigram LM can sample alternative segmentations from its lattice; BPE needs the separate BPE-dropout (Provilkov et al., ACL 2020) workaround.
6. **B.** Chapter 04: `▁` (U+2581) is SentencePiece's printable placeholder for whitespace; tokens starting with `▁` were word-initial in the raw stream and decoding is a single replace back to space.
7. **C.** Chapter 04 recommends `character_coverage=0.9995` for languages with large character sets (CJK, historical texts) to keep the base vocabulary small; `1.0` is the recommendation for small-alphabet languages like English.
8. **B.** Chapter 05: the family emoji is five code points (three emoji + two ZWJ) in Python's code-point count, but UAX #29 groups them into one grapheme cluster. This is the canonical motivating example for grapheme-aware counting.
9. **C.** Chapter 05: NFKC collapses compatibility variants such as superscript digits and full-width Latin to their base forms. The trade-off called out in the chapter is loss of typographic/mathematical distinction (e.g. `x²` and `x2` become the same).
10. **C.** Chapter 08: `kv_cache_bytes = B · L_max · N_layers · 2 · N_kv_heads · d_head · sizeof(dtype)`. GQA/MQA shrink the cache by the factor `N_heads / N_kv_heads`, which is exactly why LLaMA-2 70B, LLaMA-3, Mistral, and Qwen all adopt it.
