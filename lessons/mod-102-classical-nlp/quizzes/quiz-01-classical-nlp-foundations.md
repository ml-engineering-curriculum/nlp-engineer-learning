# Quiz 01 · Classical NLP Foundations

Covers chapters 01-10 of this module. Eleven multiple-choice questions, one answer per question. Answers and short explanations are at the bottom.

**Suggested time:** 20 minutes.
**Prerequisites:** Chapters 01-10.

---

## Questions

### 1. Why classical layers keep shipping

A compliance reviewer asks why your production PII-redaction service still runs a regex and gazetteer layer in front of a neural NER rather than "just a modern LLM". Which answer best reflects the engineering reasons given in chapter 01?

- A. The team has not yet migrated; the classical layer is scheduled for removal.
- B. Regex and gazetteers are kept for determinism, auditability, sub-millisecond latency, offline execution, and cold-start on new patterns — properties the neural layer does not automatically provide.
- C. LLMs cannot produce text output, so redaction must be done by regex.
- D. Regex is retained purely for backwards compatibility with the old dashboard.

### 2. The pattern that ate Cloudflare

A teammate proposes the WAF rule `^(.*\s)*(user|USER)\s*=\s*(.+)$` against untrusted input with Python's stdlib `re`. Based on chapter 02, what is the main risk and the preferred mitigation?

- A. No risk — Python's `re` uses a DFA under the hood, so matching is always linear.
- B. The risk is a Unicode property mismatch; fix it by passing `re.UNICODE`.
- C. The risk is catastrophic backtracking on nested/ambiguous quantifiers; switch to RE2 (or Rust `regex`), which guarantees `O(n × m)` matching and cannot backtrack.
- D. The risk is memory; reduce it by compiling with `re.compile(..., re.MULTILINE)`.

### 3. Unicode-correct regex

You need to match "any letter" across Latin, Cyrillic, and Han text, and you want the pattern to also recognise grapheme clusters for emoji with ZWJ. Which chapter 02 recipe is correct?

- A. Use stdlib `re` with `[A-Za-z]` and `re.IGNORECASE`.
- B. Use stdlib `re` with `\w`; it already covers every Unicode letter.
- C. Use the third-party `regex` package with `\p{L}` for letters and `\X` for grapheme clusters, after NFC/NFKC-normalising the input at the pipeline boundary.
- D. Use PCRE's backreferences to re-match combining marks.

### 4. The point of an FST over a regex chain

You have three ordered `re.sub` calls — currency → digits-to-words → case-fold — and your product team wants to run the pipeline *backwards* (spoken → written) for an ASR post-processor. Chapter 03 argues you should reach for an FST. Which property is the deciding one?

- A. FSTs are faster than regex on short strings.
- B. FSTs compose with `∘`, and inversion (`A⁻¹`) swaps input/output tapes, so one grammar covers both TN (written→spoken) and ITN (spoken→written). A chain of `re.sub` calls has neither property.
- C. FSTs are easier to write than regex.
- D. FSTs are implemented in pure Python, so they have no native-code surface.

### 5. Where the UAX #29 sentence splitter earns its keep

Your pipeline ingests Japanese and English product reviews with inputs like `Dr. Smith arrived at 3.14 p.m. 彼はコーヒーを飲んだ。`. Chapter 04 lists three sentence-splitting approaches. Which combination of claims is correct?

- A. `str.split(".")` is fine as long as the locale is set to `ja_JP`.
- B. ICU's locale-aware `BreakIterator.getSentenceInstance(...)` (UAX #29 with CLDR abbreviation tailoring) correctly splits on `.`, `。`, `؟`, and known abbreviations per locale; Punkt-style statistical splitters are the fallback when you need to learn domain abbreviations from unlabelled data.
- C. Only a neural splitter can handle CJK full-stops; rules are English-only.
- D. Sentence splitting is irrelevant once a tokenizer runs.

### 6. Casefold vs. lower on Turkic text

Your front-door normaliser calls `text.lower()`. QA reports that `"İSTANBUL"` ends up as `"i̇stanbul"` and auth lookups against `"istanbul"` fail. Chapter 04 recommends what fix, and why?

- A. Keep `.lower()`; the issue is a font rendering bug.
- B. Replace `.lower()` with `.casefold()` — it applies Unicode-correct case folding (dotless-i, German `ß`, Greek final sigma) that `.lower()` mishandles on Turkic and a few other scripts.
- C. Switch to `str.upper().lower()`, a known idiom for Turkish.
- D. Strip all diacritics with `unicodedata.normalize('NFKD', ...)` and then `.lower()`.

### 7. Kneser-Ney vs. Laplace

Chapter 05 claims that modified Kneser-Ney remains the dominant classical LM smoothing. Which statement captures *why* Kneser-Ney beats add-1 smoothing on real corpora?

- A. Kneser-Ney adds a constant to every count, which stabilises MLE.
- B. Kneser-Ney's lower-order model estimates a word's backoff probability from the number of *distinct contexts* it appears in, not its raw frequency. A word like `Francisco` is frequent but context-restricted, so Kneser-Ney gives it a small backoff probability where add-1 would overestimate it.
- C. Kneser-Ney uses neural embeddings for rare words.
- D. Kneser-Ney is identical to stupid backoff but with a normalising constant.

### 8. Perplexity as a reporting metric

A colleague compares a character-level LM at PPL 4.1 against a BPE LM at PPL 32.0 on the same text and concludes the character LM is "better". Chapter 05 warns against this. What is wrong with the comparison?

- A. Perplexity is only meaningful in bits per character.
- B. Perplexity must be computed on the training set.
- C. Perplexity is tokeniser-dependent (the geometric mean of inverse per-token probabilities divides by the number of tokens, which differs across tokenisers) and cannot be compared across different tokenisations and vocabularies.
- D. Perplexity is always equal to exp(cross-entropy) regardless of base.

### 9. Why CRFs replaced MEMMs

Chapter 06 describes the "label bias problem" that motivated linear-chain CRFs. Which statement identifies the problem and CRFs' fix?

- A. MEMMs over-smooth frequent transitions; CRFs add Kneser-Ney smoothing on top.
- B. In an MEMM, each state's outgoing transitions are *locally* normalised, so states with few outgoing arcs concentrate probability mass regardless of the observation — the next tags can effectively ignore the input. CRFs normalise over the entire sequence (partition function `Z(w)`), so this bias disappears.
- C. CRFs replaced MEMMs because they decode with Viterbi; MEMMs do not.
- D. CRFs can only run on GPUs, so they superseded MEMMs for throughput.

### 10. Choosing a dependency parser decoder

Your production text includes German and Czech, which routinely require non-projective dependency trees (crossing arcs). Chapter 07 lists two decoding families. Which pairing is correct?

- A. Nivre's arc-eager transition system is `O(n)` and natively handles non-projective arcs without extensions.
- B. CKY is `O(n³)` and handles all dependency structures natively.
- C. Eisner's algorithm is an `O(n³)` dynamic program for *projective* trees; non-projective trees require Chu-Liu-Edmonds' Maximum Spanning Tree algorithm on a graph of scored arcs.
- D. Both projective and non-projective trees require a neural biaffine decoder — there is no classical option.

### 11. Pick the layer

A product team asks you to design TTS front-end text normalisation ("USD 12.30 on 07/04/2024" → spoken form) for a smart speaker. Latency budget is ~10 ms end-to-end; a mis-verbalised amount is a business incident. Based on chapter 10's five-question framework (and chapters 03 and 09), which recipe fits?

- A. Zero-shot an LLM with a strong prompt; retry on failure.
- B. One Python regex per semiotic class, concatenated as `re.sub` calls, no other layer.
- C. A WFST cascade (e.g., `pynini` / `nemo-text-processing`-style) as the decisive layer, with ordered composition over semiotic-class grammars and an invertible ITN grammar sharing the same source of truth. Neural TN components, if used, are post-corrected by the FST.
- D. Train a transformer from scratch on verbalised numbers only.

---

## Answer key

1. **B.** Chapter 01, "What classical NLP is genuinely better at": determinism, auditability, latency/cost, reversibility, cold-start, and tight resource envelopes are listed as the properties that keep classical layers in production. The chapter's hybrid-pipeline diagram puts rule-based PII guardrails around the neural core for exactly these reasons.
2. **C.** Chapter 02's "Catastrophic backtracking" section names nested/ambiguous quantifiers (`^(.*\s)*(user|USER)\s*=\s*(.+)$` is one of the canonical examples) and cites the Cloudflare 2019 outage. The recommended fixes list RE2 / Rust `regex` first — both reject backtracking and guarantee `O(n × m)`.
3. **C.** Chapter 02, "Unicode-correct regex": stdlib `re` does not implement Unicode property escapes, so the chapter recommends the third-party `regex` package with `\p{L}` for letters and `\X` for grapheme clusters, with NFC/NFKC applied at the boundary.
4. **B.** Chapter 03, "The three operations that make FSTs powerful" and "When to reach for an FST instead of a regex": composition (`A ∘ B`) and inversion (`A⁻¹`) are the two properties a `re.sub` chain cannot provide; inversion is what lets a single TN grammar also serve as ITN.
5. **B.** Chapter 04, "The three approaches": ICU's `BreakIterator` implements UAX #29 with per-locale CLDR tailoring (Japanese `。`, Arabic `؟`, English abbreviations), and Punkt is the statistical fallback when you need to learn abbreviations from unlabelled domain text. Rule-based is the recommended default for structured, mostly-clean, multilingual text.
6. **B.** Chapter 04, "Casing policy": `str.lower()` mishandles Turkish dotless-i (`İ` → `i̇`), German `ß`, and Greek final-sigma. `str.casefold()` is the Unicode-correct operation; the chapter calls this "the perennial trap" and cites production auth bugs.
7. **B.** Chapter 05, "Kneser-Ney (and modified Kneser-Ney)" — the insight is that the backoff probability should depend on the number of distinct contexts a word appears in, not its raw frequency. `Francisco` is the chapter's example of a frequent but context-restricted word.
8. **C.** Chapter 05, "Perplexity, the standard evaluation": "Cannot be compared across tokenisers. A per-character model, a per-word model, and a BPE model produce different `N`." Perplexity is only comparable at the same tokenisation and vocabulary.
9. **B.** Chapter 06, "Maximum Entropy Markov Models and the 'label bias' problem": MEMMs normalise locally per state; CRFs normalise globally via `Z(w)` (partition function), which removes the bias. This is the explicit motivation for linear-chain CRFs per Lafferty et al.
10. **C.** Chapter 07, "Graph-based (Eisner / MST)": Eisner is `O(n³)` and projective-only; Chu-Liu-Edmonds (MST) is the decoder for non-projective trees needed by German, Czech, Latin, Russian, and other free-word-order languages.
11. **C.** Chapter 10, Case 3 ("TTS text normalisation for a smart speaker"): the answer is a classical WFST cascade — the problem has enumerable semiotic classes, millisecond latency budget, extreme auditability on the tail, and a shared TN/ITN grammar. Chapter 03 points to `nemo-text-processing` as the modern reference; chapter 10 explicitly says "every serious production system runs the neural output through an FST safety net".
