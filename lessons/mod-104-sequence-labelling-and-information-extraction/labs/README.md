# Labs for mod-104-sequence-labelling-and-information-extraction (Sequence Labelling & Information Extraction: NER, Relations, Events, Coreference)

Guided, hands-on sessions. Each lab is scoped to ~60 minutes, stays inference-only or data-only (no end-to-end training), and does not duplicate the module's exercises.

- [Lab 01 · Tagging-Scheme and seqeval Scoring Safari](lab-01-tagging-scheme-and-seqeval-scoring-safari.md) — chapters 02-03. Measure BIO ↔ BIOES conversion, strict vs. lenient seqeval, the subword-alignment audit, and the `is_split_into_words` footgun directly on CoNLL-2003.
- [Lab 02 · BIO-Repair and Constrained-Viterbi Safari](lab-02-bio-repair-and-constrained-viterbi-safari.md) — chapters 04-05. Measure the raw invalid-transition rate of a pretrained softmax NER head, compare greedy + BIO repair against constrained Viterbi, and nail chapter 05's "within 0.1 F1 at < 1 ms/sent" claim.
- [Lab 03 · Sliding-Window Stride and Cross-Window Dedup Safari](lab-03-sliding-window-stride-and-cross-window-dedup-safari.md) — chapter 07. Measure the unstrided truncation tax, the stride that reaches full coverage, cross-window disagreement rate, and the F1 delta across max-score / first-window / logit-average merge strategies.
