# Lab 02 · Sentence-Segmentation and Lemmatisation Safari

**Duration:** ~60 minutes.
**Prerequisites:**

- Chapter [04](../04-sentence-segmentation-lemmatisation-and-casing.md).
- Python 3.10+.
- `pip install nltk pysbd spacy`. Then `python -m spacy download en_core_web_sm` once.
- NLTK data: `python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet')"`.
- Optional: `pip install PyICU` for the ICU `BreakIterator` demo. If PyICU will not install cleanly in your environment, the lab still runs — treat the ICU block as read-only reading.

## Objective

Observe how the three sentence-segmentation approaches (rule-based UAX #29, statistical Punkt, neural spaCy) and the two lemma-reduction approaches (Snowball stemming, WordNet / spaCy lemmatisation) handle the same inputs. By the end you should be able to:

- Point at a sentence where ICU/UAX #29 and Punkt disagree and explain *why*, grounded in chapter 04.
- Show that `casefold()` and `lower()` diverge on a Turkic input, and connect that to the "perennial trap" chapter 04 names.
- Produce a side-by-side table of stems vs. lemmas on a short English passage and defend which you would ship for BM25 search vs. for a neural IE component.

Unlike [`exercise-03`](../exercises/exercise-03-spacy-pipeline-with-rule-based-components.md) (which asks you to *compose* a spaCy pipeline with your own components) and the exercises generally, this lab is a guided measurement of pre-built components.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "nltk>=3.9" "pysbd>=0.3.4" "spacy>=3.7"
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet')"
```

Working file `segmenter_safari.py`:

```python
import pysbd
import spacy
from nltk.tokenize import PunktSentenceTokenizer
from nltk.stem.snowball import SnowballStemmer
from nltk.stem import WordNetLemmatizer

nlp   = spacy.load("en_core_web_sm")
punkt = PunktSentenceTokenizer()
pysbd_en = pysbd.Segmenter(language="en", clean=False)
```

## Steps

### Step 1 — Where sentence splitters disagree (chapter 04)

Pick inputs chapter 04 flags as hard: abbreviations, decimal numbers, quotes, non-ASCII terminators, missing terminators.

```python
INPUTS = [
    # 1. Abbreviations and decimals (the classic Punkt test case).
    "Dr. Smith arrived at 3.14 p.m. He said hi.",
    # 2. Quotes around a period.
    'She said "it was true." Then he left.',
    # 3. Non-ASCII terminators (CJK full stop).
    "東京は晴れです。京都は雨です。",
    # 4. No terminal punctuation at all (chat-style).
    "ok sounds good talk later",
    # 5. Ellipsis mid-sentence.
    "He paused… then kept walking. Finally it ended.",
]

def splitters(text):
    return {
        "pysbd":         pysbd_en.segment(text),
        "nltk.punkt":    list(punkt.tokenize(text)),
        "spacy.senter":  [s.text for s in nlp(text).sents],
    }

for i, text in enumerate(INPUTS, 1):
    print(f"\n[{i}] input: {text!r}")
    for name, sents in splitters(text).items():
        print(f"    {name:14s} ({len(sents)} sent): {sents}")
```

**Expected shape:**

- All three agree on inputs (1) and (2) most of the time; `pysbd` was explicitly built around chapter 04's "Pragmatic Segmenter" rules and holds up on abbreviations.
- On (3), the CJK full stop `。` is a sentence terminator only if the segmenter is locale-aware. `pysbd` with `language="en"` and NLTK Punkt English will typically **not** split; spaCy's `senter` on an English model may or may not — it depends on the training data. The chapter 04 recipe is to route by language (chapter 09) *first* and pick a segmenter per locale.
- On (4), with no terminator, all three tend to return one sentence, as expected.
- On (5), ellipsis is a known edge case — segmenters differ on whether `…` ends a sentence.

**Checkpoint:** find at least one sentence in the inputs where two of the three tools disagree. Write one sentence on which answer you would call "right" for a search-indexing pipeline (longer sentences preserve context for BM25) vs. for an extraction pipeline (shorter sentences give cleaner spans for a `DependencyMatcher`).

### Optional (if PyICU installs) — ICU locale-aware splitting

```python
# Only run if `pip install PyICU` succeeded in your environment.
try:
    import icu
    def icu_sentences(text, locale):
        it = icu.BreakIterator.createSentenceInstance(icu.Locale(locale))
        it.setText(text)
        start, out = it.first(), []
        for end in it:
            seg = text[start:end].strip()
            if seg:
                out.append(seg)
            start = end
        return out

    print("\nICU demo:")
    print("  en_US on English:", icu_sentences("Dr. Smith arrived at 3.14 p.m. He said hi.", "en_US"))
    print("  ja     on Japanese:", icu_sentences("東京は晴れです。京都は雨です。", "ja"))
except ImportError:
    print("PyICU not installed — skipping ICU demo. Reread chapter 04 'A locale-aware Python example'.")
```

**Expected shape:** with `en_US`, ICU uses CLDR-tailored English abbreviations and splits on `.`. With `ja`, the same call splits correctly on `。`. This is exactly the chapter 04 claim: "the same call with `locale='ja'` correctly splits on `。` and treats CJK punctuation."

### Step 2 — `casefold()` vs. `lower()` on Turkic input (chapter 04)

```python
SAMPLES = ["İSTANBUL", "Istanbul", "straße", "ΆΛΦΑ"]
for s in SAMPLES:
    print(f"\ninput: {s!r}")
    print(f"  .lower()   : {s.lower()!r}")
    print(f"  .casefold(): {s.casefold()!r}")
```

**Expected shape:**

- `"İSTANBUL".lower()` on a POSIX locale yields `'i̇stanbul'` — a lowercase `i` with a combining dot above (`U+0307`). `.casefold()` yields the same visual string, but the chapter's point is that case-folding is specified as "equality for caseless matching"; use it at pipeline boundaries so downstream equality checks (e.g., auth lookups against `"istanbul"`) behave correctly in combination with NFC normalisation. **Note** that pure `.casefold()` alone does not resolve the Turkic dotless-i question locale-correctly — chapter 04 says to pair `casefold()` with "locale-aware upstream code" (ICU `UnicodeString.foldCase()` or Python 3.12+ with a known locale).
- `"straße".lower()` leaves `ß` unchanged; `.casefold()` maps `ß → ss`. This is exactly why chapter 04 recommends `casefold()` over `lower()` for case-insensitive comparisons.
- `"ΆΛΦΑ"` (Greek) shows that both `.lower()` and `.casefold()` handle Greek sigma/final-sigma correctly in simple cases; the trap is in the Turkic entry above.

**Checkpoint:** chapter 04 names this "the perennial trap" and cites production auth outages ("Spotify's Turkey `i` bug"). You should be able to state — in one sentence — the rule you now owe to every normaliser you write.

### Step 3 — Stem vs. lemma, side by side (chapter 04)

```python
TEXT = "The children were running fastest after the noisy geese had flown."

# 1. Snowball stemmer (rule-based, deterministic, often a non-word)
stem = SnowballStemmer("english")
stems = [stem.stem(t) for t in TEXT.split()]

# 2. WordNet lemmatiser (requires a POS hint to be accurate)
lemm = WordNetLemmatizer()
#    Without a POS tag, WordNet defaults to noun, which lemmatises "running" to "running".
lemmas_noun_default = [lemm.lemmatize(t) for t in TEXT.split()]
#    With a verb POS hint, "running" → "run".
lemmas_verb_hint    = [lemm.lemmatize(t.lower(), pos="v") for t in TEXT.split()]

# 3. spaCy lemmatiser (POS-aware via the tagger that runs upstream)
doc = nlp(TEXT)
lemmas_spacy = [(t.text, t.lemma_, t.pos_) for t in doc]

print("tokens:", TEXT.split())
print("stem:  ", stems)
print("lem(noun default):", lemmas_noun_default)
print("lem(verb hint)   :", lemmas_verb_hint)
print("spaCy (text, lemma, pos):")
for row in lemmas_spacy:
    print(" ", row)
```

**Expected shape:**

- Snowball produces non-words such as `children → children`, `were → were`, `running → run`, `fastest → fastest` (not always — Snowball is conservative on irregulars).
- WordNet with its default `pos="n"` fails to lemmatise verb forms (`running` stays as `running`); giving `pos="v"` reduces `running → run`.
- spaCy's lemmatiser, driven by the upstream POS tagger, reduces `children → child`, `were → be`, `running → run`, `fastest → fast`, `geese → goose`, `flown → fly` — the "always a real word" property chapter 04 attributes to lemmatisation.

**Checkpoint:** read chapter 04's "Stemming vs. lemmatisation" table and connect each row to a cell you just produced:

- `children → child` (lemma) vs. `children → children` (Snowball) — the lemma is user-visible and *must* be a real word for an IE/NLU consumer.
- `running → run` (Snowball) matches spaCy's `running → run` — on regular English verbs, stem and lemma can coincide.
- `fastest → fastest` (Snowball) vs. `fastest → fast` (spaCy) — lemmatisation reduces superlatives; stemming is conservative.

### Step 4 — Stop-word lists are policy, not folklore (chapter 04)

```python
# Grab three widely-used English stop-word lists and inspect them.
from nltk.corpus import stopwords as nltk_stop
try:
    nltk_en = set(nltk_stop.words("english"))
except LookupError:
    import nltk; nltk.download("stopwords")
    nltk_en = set(nltk_stop.words("english"))

spacy_en = nlp.Defaults.stop_words

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as sklearn_en

print(f"nltk    stop-word count: {len(nltk_en)}")
print(f"spacy   stop-word count: {len(spacy_en)}")
print(f"sklearn stop-word count: {len(sklearn_en)}")
print(f"in spaCy but NOT in NLTK: {sorted(spacy_en - nltk_en)[:15]} …")
print(f"in NLTK but NOT in spaCy: {sorted(nltk_en - spacy_en)[:15]} …")
```

**Expected shape:** chapter 04 says "NLTK's English list has 179 words in v3.9. spaCy's has ~326. Sklearn's has 318. No list is authoritative." Your counts should roughly agree (minor version drift happens); the set-difference view makes it obvious that these lists have *different opinions* about function words.

**Checkpoint:** chapter 04's rule — "Store the stop-word list *in your repo*, not by name from a library" — is now a concrete concern. Pick one list, copy the words into a file in your lab folder (`stopwords_en.txt`), and treat it as pinned. Chapter 04 also warns: "Never strip stop-words before a neural model unless you have benchmark evidence it helps that specific task."

## What to hand in

A short note (one page) containing:

1. The sentence from Step 1 on which at least two of the three splitters disagree, with your call on which split you would ship and why.
2. The `.lower()` vs. `.casefold()` row for `"straße"` and your one-sentence rule.
3. The stem-vs-lemma table from Step 3 (five tokens is enough) with one sentence on which you would feed to a BM25 index vs. to a spaCy `DependencyMatcher`.
4. The size difference between any two of the three stop-word lists and one example of a word only one of them contains.

## Where to go next

- Chapter 04's "Putting it together" section stitches these pieces into a per-language front-door pipeline. Build it yourself in [`exercise-01`](../exercises/exercise-01-regex-and-fst-normaliser.md) if you have not already.
- Chapter 09's language-routing layer determines *which* locale you feed into the segmenter and lemmatiser. [`exercise-04`](../exercises/exercise-04-language-identification-and-routing.md) exercises that layer.
- For agglutinative or templatic languages, Snowball is too shallow — chapter 03 points at HFST/`foma` morphological FSTs as the correct tool.
