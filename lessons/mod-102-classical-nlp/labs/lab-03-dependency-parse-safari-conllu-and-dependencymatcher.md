# Lab 03 · Dependency-Parse Safari: Reading CoNLL-U and DependencyMatcher Patterns

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapters [07](../07-parsers-dependency-and-constituency.md) and [08](../08-composing-pipelines-spacy-nltk-stanza-corenlp.md).
- Python 3.10+.
- `pip install spacy stanza`. Then `python -m spacy download en_core_web_sm` once, and `python -c "import stanza; stanza.download('en')"` once.
- Disk/network for the spaCy small English model (~12 MB) and Stanza English UD model (~500 MB) — or pre-cached copies.

## Objective

Read dependency parses the way a working NLP engineer does — by eye, in CoNLL-U, with a `DependencyMatcher` pattern that extracts something structured from the tree. By the end you should be able to:

- Read a CoNLL-U table and reconstruct the parse tree from the `HEAD` column.
- Compare spaCy's transition-based parser and Stanza's biaffine graph-based parser on the same sentences, and spot where the two disagree.
- Author a `DependencyMatcher` pattern and show it fires exactly where a plain string or `PhraseMatcher` pattern would fail.

Unlike [`exercise-03`](../exercises/exercise-03-spacy-pipeline-with-rule-based-components.md) (which asks you to *compose* a six-component pipeline end-to-end with a NER comparison), this lab is a guided reading of parser output for a handful of carefully chosen sentences.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "spacy>=3.7" "stanza>=1.7"
python -m spacy download en_core_web_sm
python -c "import stanza; stanza.download('en')"
```

Working file `parse_safari.py`:

```python
import spacy
import stanza
from spacy.matcher import DependencyMatcher

nlp_spacy  = spacy.load("en_core_web_sm")
nlp_stanza = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse", verbose=False)
```

## Steps

### Step 1 — Print a parse the way CoNLL-U does (chapter 07)

Pick a sentence from the chapter's running example and print it in the CoNLL-U layout. Chapter 07's fields are `ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC`.

```python
SENT = "The cat sat on the mat."

def spacy_to_conllu(doc):
    rows = []
    for sent in doc.sents:
        for i, tok in enumerate(sent, start=1):
            head_idx = 0 if tok.dep_ == "ROOT" else (tok.head.i - sent.start + 1)
            rows.append((i, tok.text, tok.lemma_, tok.pos_, tok.tag_, "_",
                         head_idx, tok.dep_.lower(), "_", "_"))
    return rows

print("spaCy CoNLL-U-ish output:")
print(f"{'ID':>2} {'FORM':<8} {'LEMMA':<8} {'UPOS':<6} {'XPOS':<5} {'HEAD':>4} {'DEPREL':<10}")
for row in spacy_to_conllu(nlp_spacy(SENT)):
    print(f"{row[0]:>2} {row[1]:<8} {row[2]:<8} {row[3]:<6} {row[4]:<5} {row[6]:>4} {row[7]:<10}")
```

**Expected shape (your exact labels may differ slightly by model version):**

```
 1 The      the      DET    DT       2 det
 2 cat      cat      NOUN   NN       3 nsubj
 3 sat      sit      VERB   VBD      0 root
 4 on       on       ADP    IN       3 prep
 5 the      the      DET    DT       6 det
 6 mat      mat      NOUN   NN       4 pobj
 7 .        .        PUNCT  .        3 punct
```

Chapter 07 prints this same sentence as a UD tree (`sat → cat` via `nsubj`, `sat → mat` via `obl` through the preposition `on`). Note that spaCy's small English model sometimes still emits the older Stanford-dependency labels (`prep`, `pobj`) instead of UD's (`case`, `obl`); chapter 08 flags this when it calls Stanza the "UD-accuracy" choice.

**Checkpoint:** redraw the tree on paper from the `HEAD` column alone — every non-root token points at its head's ID. Chapter 07 says "every non-root word has exactly one head"; confirm this invariant holds in your table.

### Step 2 — Same sentence, two parsers (chapter 07, chapter 08)

Now run the same sentence through Stanza's biaffine graph-based parser and compare.

```python
def stanza_to_conllu(doc):
    rows = []
    for sent in doc.sentences:
        for w in sent.words:
            rows.append((w.id, w.text, w.lemma, w.upos, w.xpos or "_",
                         w.head, w.deprel))
    return rows

print("\nStanza CoNLL-U output:")
print(f"{'ID':>2} {'FORM':<8} {'LEMMA':<8} {'UPOS':<6} {'XPOS':<5} {'HEAD':>4} {'DEPREL':<10}")
for row in stanza_to_conllu(nlp_stanza(SENT)):
    print(f"{row[0]:>2} {row[1]:<8} {row[2]:<8} {row[3]:<6} {row[4]:<5} {row[5]:>4} {row[6]:<10}")
```

**Expected shape:** Stanza returns true Universal Dependencies labels. On `"The cat sat on the mat."` you should see `on` with `DEPREL=case`, and `mat` as a direct dependent of `sat` with `DEPREL=obl`, not `pobj` through `on`. This is the UD scheme chapter 07 names as the cross-lingual default and chapter 08 calls out as Stanza's main strength.

**Checkpoint:** chapter 07 says "the parsing interface — CoNLL-U trees, DependencyMatcher patterns, span queries — is what actually ships in production code." You have just seen that two correct parsers produce structurally equivalent but label-level different output — picking one toolkit over the other is partly a choice about *which annotation scheme* downstream code consumes.

### Step 3 — Where the two parsers disagree (chapter 07)

Pick sentences where attachment is ambiguous and compare:

```python
SENTENCES = [
    "I saw the man with the telescope.",          # classic PP-attachment ambiguity
    "The scientists who studied the ancient manuscripts carefully recorded their findings.",
    "The old man the boats.",                     # garden-path sentence
    "Flying planes can be dangerous.",            # noun-phrase vs. gerund ambiguity
    "She said she would call tomorrow.",          # clausal complement
]

def summary(parser_name, doc_rows):
    # Return (head_of_prep, head_of_ambiguous_target) tuples per sentence for a quick visual diff.
    return [(r[1], r[6], r[7]) for r in doc_rows]

for s in SENTENCES:
    print(f"\n{s}")
    sp_rows = spacy_to_conllu(nlp_spacy(s))
    st_rows = stanza_to_conllu(nlp_stanza(s))
    print("  spaCy :", [(r[1], r[6], r[7]) for r in sp_rows])
    print("  stanza:", [(r[1], r[5], r[6]) for r in st_rows])
```

**Expected shape:** you will see label differences on every sentence and *structural* differences on at least one. The point of chapter 07's UAS/LAS metric is exactly to measure this disagreement against a human-annotated gold tree.

**Checkpoint:** chapter 07 cautions that "LAS numbers are only meaningful within the same UD treebank and version. Do not compare a parser trained on `en_ewt` v2.13 to one trained on `en_gum` v2.11 and conclude one is 'better'." You have just seen two parsers on *no* gold tree at all — the disagreement is informative, but by itself it does not say which is right. Chapter 08 picks between them on different criteria (speed and ergonomics vs. multilingual UD accuracy).

### Step 4 — Rules over trees beat rules over strings (chapter 07, chapter 08)

String regex cannot easily express "verbs of acquisition whose subject and object are both proper nouns". A `DependencyMatcher` pattern can — and the same pattern survives word order and voice changes a surface regex would miss.

```python
matcher = DependencyMatcher(nlp_spacy.vocab)
pattern = [
    {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": {"IN": ["acquire", "buy", "purchase"]}}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "subj",
     "RIGHT_ATTRS": {"DEP": "nsubj", "POS": {"IN": ["NOUN", "PROPN"]}}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "obj",
     "RIGHT_ATTRS": {"DEP": "dobj", "POS": {"IN": ["NOUN", "PROPN"]}}},
]
matcher.add("ACQUISITION", [pattern])

NEWS = [
    "Microsoft acquired Activision Blizzard in 2023.",
    "In 2023, Microsoft acquired Activision Blizzard.",      # fronted PP; same tree
    "Activision Blizzard was acquired by Microsoft.",        # passive; dependency labels differ
    "Google bought YouTube for $1.65 billion.",
    "Microsoft said the acquisition would benefit gamers.",  # no acquisition verb head
]

for text in NEWS:
    doc = nlp_spacy(text)
    hits = matcher(doc)
    if not hits:
        print(f"[no match] {text!r}")
    for match_id, token_ids in hits:
        verb_i, subj_i, obj_i = token_ids
        print(f"[match]    {text!r} → {doc[subj_i].text} {doc[verb_i].text} {doc[obj_i].text}")
```

**Expected shape:**

- Sentences 1, 2, and 4 fire: subject-verb-object is intact regardless of where the time adjunct sits. A surface regex like `r'(\w+) acquired (\w+)'` would miss sentence 2 (because of the fronted "In 2023,") unless you pre-skipped the comma clause.
- Sentence 3 (passive) typically does **not** fire with this pattern — passive has `nsubjpass` and the agent is attached via a `by` phrase. Chapter 07's point is that the `DependencyMatcher` grammar makes this surface easy to extend; chapter 08 calls out exactly this "add an active/passive variant" move as the kind of edit rule-based layers absorb cheaply.
- Sentence 5 does not fire because there is no verb head whose lemma is `acquire|buy|purchase` with the right arguments — the rule correctly declines to fire on a nominalisation.

**Checkpoint:** reread chapter 07's `REL_OP` list (`>`, `<`, `<<`, `>>`, `$-`, `$+`) and extend the pattern above to also match a passive construction (`RIGHT_ATTRS: {"DEP": "nsubjpass"}` plus a `by`-PP child). Confirm that sentence 3 now fires. This is the chapter 08 claim that `DependencyMatcher` is a first-class member of a production pipeline, not an afterthought.

### Step 5 — Spot the tag that looks wrong (chapter 06, chapter 08)

Parsers lean on POS taggers (chapter 06); a wrong POS tag can propagate to a wrong attachment. Find one in your data:

```python
WEIRD = [
    "Time flies like an arrow.",
    "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo.",
    "The complex houses married and single soldiers.",
]
for s in WEIRD:
    doc = nlp_spacy(s)
    print(f"\n{s}")
    for t in doc:
        print(f"  {t.text:>12}  pos={t.pos_:<6} tag={t.tag_:<5} dep={t.dep_:<10} head={t.head.text}")
```

**Expected shape:** at least one of these sentences is tagged in a way that a human reader would call "surprising". Chapter 08 notes that spaCy's classical POS layer is the averaged perceptron (chapter 06); chapter 06 adds that classical POS taggers are "slightly less accurate on the tail (no global normalisation)" than a CRF or a neural tagger.

**Checkpoint:** pick one token whose POS or dependency label looks wrong and write one sentence on how you would patch it in production — the choices chapter 08 names are `attribute_ruler` (POS overrides), gazetteer `EntityRuler` (NER override), or a `DependencyMatcher` pattern that works around the wrong tag.

## What to hand in

A short note (one page) containing:

1. The CoNLL-U-style table for `"The cat sat on the mat."` under both spaCy and Stanza, with one sentence on the label-scheme difference you observed.
2. One sentence from Step 3 where spaCy and Stanza disagree *structurally* (not just in label), with your reading of which parse better reflects the sentence meaning and why.
3. Your extended `DependencyMatcher` pattern from Step 4 (the passive-aware version) and the sentence it now catches.
4. One "surprising" POS or dependency label from Step 5, with the production patch you would apply from chapter 08's list.

## Where to go next

- Chapter 08's worked hybrid pipeline composes a spaCy parser, a scispaCy model, gazetteer matchers, and a KenLM anomaly score. Build it for a domain of your choice via [`exercise-03`](../exercises/exercise-03-spacy-pipeline-with-rule-based-components.md).
- Chapter 07's "Rule-based matching over parse trees" section introduces Stanford Semgrex and Tregex. If your production stack already runs a JVM, try the same extraction via `CoreNLPClient`'s `semgrex` endpoint and compare expressiveness.
- For non-projective dependency parsing (chapter 07's "Graph-based (Eisner / MST)" section), repeat Step 2 on a German or Czech sentence with Stanza's German or Czech UD model.
