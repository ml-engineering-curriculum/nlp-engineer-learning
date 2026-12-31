# Quiz 01 · Sequence Labelling and Information Extraction

Covers chapters 01-13 of this module. Twelve multiple-choice questions, one answer per question. Answers and short explanations are at the bottom.

**Suggested time:** 25 minutes.
**Prerequisites:** Chapters 01-13.

---

## Questions

### 1. Picking the paradigm

A compliance team needs a hot-path NER system for SEC filings. The ontology is fixed (parties, tickers, dollar amounts), auditors want to see a calibratable score for every span, latency has to be < 50 ms per paragraph, and labelled data exists in bulk. Which of chapter 01's two paradigms is the right first choice?

- A. Decoder-LLM extraction (Path B) — zero-shot flexibility beats fine-tuning for compliance.
- B. Tagger-first encoder + per-token head (Path A) — deterministic latency, calibratable probabilities, small footprint, and auditable per-span scores are the rung-1 conditions chapter 01 names for Path A.
- C. A rule-only system — anything with learnable parameters is unauditable.
- D. There is no choice to make; the two paradigms are the same model served differently.

### 2. Why token-level accuracy is the wrong metric

A teammate reports 98 % token-level accuracy on a CoNLL-2003 NER model and wants to ship. Chapter 02 pushes back because:

- A. Token-level accuracy is only valid for POS tagging, not NER.
- B. Roughly 83 % of CoNLL-2003 tokens are `O`, so a model that predicts `O` everywhere already scores ~98 %; entity-level precision, recall, and F1 over spans are the right metrics, and `seqeval` in `mode="strict"` with the correct `scheme=` is the standard way to compute them.
- C. Token-level accuracy under-counts because `-100`-ignored positions are treated as wrong by default.
- D. Token-level accuracy only works on BIOES, never on BIO.

### 3. First-subword-only and `-100`

Why does the Hugging Face alignment recipe in chapter 03 assign the word label to the *first* subword only and set every continuation subword to `-100`?

- A. `-100` is a sentinel for `[CLS]`; using it elsewhere silently corrupts the loss.
- B. Labelling every subword `I-DIS` for a four-subword disease word teaches the model that `##or`, `##rha`, `##ge` are `I-DIS` in words that are not diseases — biasing toward false positives. The first subword carries the "word" identity, and `-100` makes `CrossEntropyLoss` ignore the rest via its `ignore_index` default.
- C. Only the first subword participates in attention; continuations are masked out.
- D. The tokenizer's `word_ids(...)` returns `None` for continuation subwords, so `-100` is the only legal label.

### 4. The workhorse recipe's safe defaults

You start a fresh NER fine-tune of `microsoft/deberta-v3-base` on a CoNLL-sized BIO corpus. Which configuration matches chapter 04's "safe first-shot" recipe?

- A. `learning_rate=1e-3`, no warmup, `weight_decay=0`, train 20 epochs, batch 2.
- B. `learning_rate=3e-5` (within the 2e-5–5e-5 band), effective batch 16–32, 3 epochs, `warmup_ratio=0.06`, `weight_decay=0.01`, `fp16=True`, cased base-size encoder, `DataCollatorForTokenClassification`, `load_best_model_at_end=True`.
- C. `learning_rate=1e-5`, `num_train_epochs=1`, batch 64, zero weight decay, uncased encoder.
- D. Train the tokenizer from scratch alongside the encoder every time — otherwise alignment breaks.

### 5. Does the CRF head still pay for itself?

A colleague wants to bolt a linear-chain CRF onto a `deberta-v3-base` NER model on standard CoNLL-2003. Which answer best reflects chapter 05's honest list?

- A. Always add a CRF — it reliably buys 2–3 F1 on any transformer NER.
- B. On a base-size transformer with a CoNLL-scale corpus, the CRF typically moves F1 by ≤ 0.3 (within seed noise). Small domain corpora with a base encoder are where CRFs still buy ~0.5–1.5 F1; on `-large` encoders or long-context NER the gain shrinks and the forward-backward cost rises. "Greedy softmax + BIO-invalidity repair" captures almost all of the benefit at inference cost.
- C. CRFs are forbidden on transformers because the softmax head is incompatible with the forward algorithm.
- D. CRFs only apply to character-level LSTMs; the term is a category error for transformers.

### 6. Where span-based NER earns its cost

Chapter 06 argues span-based NER is worth its extra compute mainly in which setting?

- A. Flat, closed-schema newswire NER like CoNLL-2003 — span-based reliably beats BIO there by 3–5 F1.
- B. Latency-critical serving with `K < 10` entity types — span enumeration is cheaper than per-token softmax.
- C. Nested entities (ACE, GENIA), growing or open schemas, and zero-shot label-aware NER (GLiNER, UniversalNER) — settings where BIO's contiguity-and-non-overlap assumption breaks or the label set is not fixed. On flat closed schemas span-based matches BIO within noise at higher cost.
- D. Only when the corpus has discontinuous entities; span-based models cannot handle flat NER at all.

### 7. Sliding windows vs. a long-context encoder

You have 3 000-token clinical notes. Entities are self-contained medications and labs, and you need deterministic serving. Chapter 07 recommends which starting point and why?

- A. Jump straight to a decoder LLM with a 128 k context — nothing else is worth measuring.
- B. Sliding windows with `return_overflowing_tokens=True`, a `stride`-overlap chunking, and max-score deduplication across overlaps: same encoder, ~1.3× cost, correct whenever entities are locally self-contained. Longformer / BigBird buys cross-sentence context at 3–5× compute and is justified only when entities depend on long-range context.
- C. A hierarchical sentence-then-document encoder — always strictly better than a windowed base model.
- D. Truncate every note to 512 tokens; log the truncation rate but ship it as a "known limitation."

### 8. Typed markers for relation extraction

Which of these matches chapter 08's description of Zhong & Chen's typed-marker pipeline, and why it beat joint models on ACE 2005 / SciERC / CoNLL04?

- A. Concatenate `[CLS] head_entity_text [SEP] tail_entity_text [SEP] sentence_text` and classify `[CLS]` — no position markers needed.
- B. Insert `[E1:TYPE] head [/E1:TYPE] … [E2:TYPE] tail [/E2:TYPE]` into the text (with marker tokens added to the tokenizer via `add_tokens` + `resize_token_embeddings`), pool the hidden state at the opening markers for head and tail, then classify over `{no_relation} ∪ RelationTypes`. The typed positional markers carry both position and type signal and consistently beat jointly-trained baselines.
- C. Freeze the encoder and train a logistic regression over entity-string TF-IDF.
- D. Use the CRF transition matrix from the NER model as the relation scorer.

### 9. Slot-filling frame accuracy

A slot-filler on MASSIVE reports 92 % intent accuracy and 88 % slot micro-F1 but ships with complaints that the product gets the user's request wrong on real conversations. Chapter 09 names the metric that matches real product experience:

- A. Token-level accuracy over the raw utterance.
- B. Macro-F1 over slot types.
- C. Semantic frame accuracy (a.k.a. exact match) — intent correct AND every slot value correct, jointly per utterance; a model can clear 88 % slot F1 and still mis-fill one slot per utterance, producing a low frame accuracy. Report intent accuracy, slot F1, and frame accuracy together.
- D. Perplexity on the user's language model prior.

### 10. Why constrained decoding is load-bearing

Chapter 10 insists that a bare "please output JSON" prompt is not enough for schema-driven extraction. The chapter's reasoning and fix are:

- A. Bare prompts always truncate the output; constrained decoding only fixes the length issue.
- B. Even strong LLMs emit malformed JSON (unclosed braces, trailing commas) on 1–5 % of calls — unrecoverable downstream. Constrained decoding (Outlines / xgrammar / provider structured-output modes such as OpenAI `response_format=json_schema`, Anthropic tool use, Gemini `response_schema`) masks logits at each token so invalid continuations are impossible by construction. Pairing the schema with enums, nullable fields, and a verbatim `quote` field is the standard way to also bound hallucination.
- C. The problem is only with open-weights models; commercial APIs never emit malformed JSON.
- D. Constrained decoding is a research curiosity and is not used in production in 2026.

### 11. The NIL detection trap in entity linking

Chapter 11 warns that evaluating an entity linker only on in-KB accuracy hides which failure, and names the standard remedy:

- A. Nothing — in-KB accuracy is the only EL metric that matters.
- B. A linker that hits 90 % in-KB accuracy while force-mapping every unlinkable mention (a novel drug, a private person, a renamed firm) to the wrong KB ID still looks great on in-KB accuracy. Report in-KB accuracy *and* a separate NIL precision / recall / F1; a threshold-based or explicit-classifier NIL detector is the standard remedy, and end-to-end EL (NER + EL) is the number that matches production.
- C. Alias-index recall — once that is high, NIL detection is free.
- D. Bag-of-Concepts F1 — the metric covers both in-KB and NIL cases without separate reporting.

### 12. The CoNLL coref average

A paper reports a single "coref F1" of 80. Chapter 12 points out that coref has several metrics because there is no single obvious way to score cluster agreement. Which metric should a paper actually report, and what does it mean?

- A. Plain token-level accuracy on the mention spans is the standard; any other number is a mistake.
- B. B³ F1 alone — it subsumes MUC and CEAF.
- C. The **CoNLL F1 average** — the arithmetic mean of MUC-F1, B³-F1, and CEAFφ4-F1 (`coval` is the reference scorer). A serious paper reports the average *and* each of the three components, because each metric penalises different error patterns (MUC is over-linking-sensitive; B³ is per-mention; CEAF uses Hungarian cluster alignment).
- D. The CoNLL metric is only for English; multilingual coref uses a different F1 entirely.

### 13. Cold-starting domain IE when gold data is scarce

You are three weeks into a legal-clause NER project with 120 labelled contracts and 40 000 unlabelled ones. Chapter 13 recommends which combined pattern, and why?

- A. Fine-tune a base encoder on the 120 labelled contracts and ship — no further steps reliably help.
- B. Switch everything to LLM-only extraction; taggers are obsolete for scarce-data domains.
- C. Combine weak supervision and active learning: write 10–30 high-precision rules to cold-start labels over the unlabelled pool; use an LLM to cover rule gaps (with per-type precision measured on a human-reviewed subset); denoise the aggregated labels with `skweak` / Snorkel-style label modelling; distil into a small tagger; then run an active-learning loop (least confidence → query-by-committee) that targets human review at the highest-disagreement examples. Settles-style AL reaches a target F1 with 30–60 % fewer labels than random sampling, and the rule + LLM + AL loop is what makes domain NER financeable.
- D. Hand-label all 40 000 unlabelled contracts first — nothing else is defensible for a regulated domain.

---

## Answer key

1. **B.** Chapter 01, "The IE ladder — and the two ways to climb it" and "Why this is harder than classification": Path A (encoder + per-token head) is explicitly the pick for "deterministic latency, calibratable probabilities, small footprint, easy to evaluate span-by-span … every regulated domain where auditors need to see the score for span `[142:178]`." Path B is called out for new schemas, low-resource tasks, and the tail.
2. **B.** Chapter 02, "Why token-level accuracy lies" and "Using seqeval": the `O`-domination makes token accuracy near-useless; entity-level precision/recall/F1 with `seqeval` in `mode="strict"` and the matching `scheme` (e.g. `IOB2`) is the community standard inherited from CoNLL-2003. Partial span matches get zero credit, not half.
3. **B.** Chapter 03, "The standard recipe: first-subword-only" and "Why only the first subword?": the first piece carries the word's identity in BPE/WordPiece; labelling every continuation subword with the word label biases the model toward false positives on subword pieces that are morphologically generic. `-100` is PyTorch `CrossEntropyLoss`'s `ignore_index`, so those positions drop out of loss and `seqeval` filters them out of evaluation.
4. **B.** Chapter 04, "The minimum viable NER fine-tune" and "Hyperparameters that actually matter": LR `2e-5`–`5e-5` (`3e-5` default), effective batch 16–32, 3 epochs on CoNLL-scale data, `warmup_ratio=0.06`, `weight_decay=0.01`, `fp16=True` on Ampere+, `DataCollatorForTokenClassification`, cased base-size encoder, `load_best_model_at_end=True`.
5. **B.** Chapter 05, "The empirical picture in 2026" and "The cheap alternative: constrained decoding": the classic 0.5–1.5 F1 BiLSTM-CRF gain does not fully transfer to transformers. CRFs still pay on small domain corpora with a base encoder, lose relevance on `-large`, and are rarely worth their Viterbi cost in long-context settings. Constrained Viterbi on the softmax logits matches a learned CRF within ~0.1 F1; "greedy + BIO repair" at inference is what most production pipelines actually run.
6. **C.** Chapter 06, "Comparing to BIO in numbers" and "Zero- and few-shot span NER": span-based beats BIO by 3–8 F1 on nested NER (ACE, GENIA) and matches BIO within 0.5 F1 on flat closed schemas at higher compute. Label-aware span models (GLiNER, UniversalNER) are the current default when there is no labelled data for a new schema. Discontinuous entities benefit from transition-based decoders, not plain span classifiers.
7. **B.** Chapter 07, "Solution 1: sliding windows" and "Solution 2: long-context encoders": sliding windows with stride overlap and max-score deduplication are the pragmatic default (same encoder, ~1.3× cost, correct when entities are locally self-contained). Longformer / BigBird buy 4 096–16 384 context at 3–5× compute and are justified when entities need cross-sentence context. The chapter also calls out max-score deduplication as what most production pipelines actually run.
8. **B.** Chapter 08, "Typed marker tokens (Zhong & Chen, 2021) — the current default" and "Failure modes": `[E1:TYPE]` / `[/E1:TYPE]` are added to the tokenizer vocabulary (missing this step is listed as pitfall #3 — "Marker tokens not added to vocab"), the hidden state at the opening marker is pooled for the head/tail representation, and the classifier scores over `{no_relation} ∪ RelationTypes`. The typed-marker pipeline is reported to beat jointly-trained models on ACE 2005, SciERC, and CoNLL04 by 1–3 F1.
9. **C.** Chapter 09, "Evaluation for slot filling": semantic frame accuracy (exact match) requires intent AND every slot value correct, jointly per utterance. Slot F1 alone hides the "right 88 % of slots on 100 % of utterances, botch one slot per utterance" failure. The chapter requires reporting intent accuracy, slot F1, and frame accuracy together.
10. **B.** Chapter 10, "Constrained decoding: how it actually works" and "Failure modes": bare prompts emit malformed JSON on 1–5 % of calls across strong models. Outlines (regex/schema → FSA over the tokenizer vocabulary, logit-masked), xgrammar, and provider structured-output modes (OpenAI `response_format={"type":"json_schema",...}`, Anthropic tool use with JSON-Schema inputs, Gemini `response_schema`) are the modern implementations. The chapter is explicit: "Never rely on a bare 'please output JSON' instruction." Pairing with enums, nullable types, and a verbatim `quote` field is the standard way to also bound hallucination.
11. **B.** Chapter 11, "Stage 3: NIL detection" and "Evaluation metrics": a system that is 90 % in-KB-accurate while linking every true-NIL mention to the wrong ID looks great on the wrong metric. Both in-KB accuracy and NIL F1 must be reported; thresholding the top-1 score or training an explicit NIL classifier (on top-1, top-2, margin, mention features) is the standard remedy. End-to-end EL (NER + EL together) is the number that matches production because NER boundary and type errors propagate.
12. **C.** Chapter 12, "Metrics: MUC, B³, CEAF, and the CoNLL average": the headline is the arithmetic mean of MUC-F1, B³-F1, and CEAFφ4-F1. The reference scorer is `coval`. MUC counts cluster-alignment edits (sensitive to over-linking); B³ is per-mention precision/recall over cluster overlap (more balanced); CEAF uses Hungarian cluster alignment. Papers report the average AND each component because the metrics disagree on which error pattern to punish.
13. **C.** Chapter 13, "Combining active learning and weak supervision" and "Query strategies for NER": the described cold-start → LLM-fill → `skweak`/Snorkel-denoise → distil-tagger → active-learning loop is the chapter's canonical pattern for domain-NER. Chapter 13 cites Settles (2010) and Shen et al. (2018) for the 30–60 % label-budget saving from AL and lists least confidence / token entropy / sequence entropy / query-by-committee / diversity-aware as the query strategies. Data-quality metrics (IAA, per-type labeller precision, coverage, redundancy) are called out as the noise ceiling of the final model.
