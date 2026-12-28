# Labs for mod-102-classical-nlp (Classical NLP: Regex / FST, n-gram LMs, Taggers, Parsers, and Production Text Normalisation)

Guided, step-by-step hands-on sessions that pair with the module's chapters. Unlike the open-ended [exercises](../exercises/), labs walk you through numbered steps with expected output and checkpoints.

- [lab-01 · Regex Engine Shootout: Backtracking, Unicode, and RE2](lab-01-regex-engine-shootout-backtracking-and-unicode.md) — reproduce catastrophic backtracking in stdlib `re`, fix it with RE2, and observe Unicode property escapes and grapheme clusters via the third-party `regex` package. Pairs with chapter 02.
- [lab-02 · Sentence-Segmentation and Lemmatisation Safari](lab-02-sentence-segmentation-and-lemmatisation-safari.md) — compare PySBD, NLTK Punkt, and spaCy sentence splitters on hard inputs; watch `casefold()` diverge from `lower()`; put stems and lemmas side by side. Pairs with chapter 04.
- [lab-03 · Dependency-Parse Safari: Reading CoNLL-U and DependencyMatcher Patterns](lab-03-dependency-parse-safari-conllu-and-dependencymatcher.md) — read CoNLL-U output from spaCy and Stanza on the same sentences, spot where they disagree, and author a `DependencyMatcher` pattern that extracts structured records a surface regex cannot. Pairs with chapters 07 and 08.
