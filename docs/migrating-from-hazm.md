# Migrating from Hazm to Rishe

Try Rishe in your browser first (no install): [Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe).

```bash
pip install rishe
```

Rishe has no Python dependencies and needs no model downloads for normalization,
tokenization, lemmatization, stemming, clitic splitting, or informal → formal
rewriting.

## 1. Fastest path: swap the import

Rishe ships drop-in wrappers in `rishe.compat` (also re-exported from the top
level) for Hazm's six preprocessing classes:

```python
# Before (Hazm)
from hazm import (
    Lemmatizer,
    Normalizer,
    SentenceTokenizer,
    Stemmer,
    TokenSplitter,
    WordTokenizer,
    sent_tokenize,
    word_tokenize,
)

# After (Rishe)
from rishe.compat import (
    Lemmatizer,
    Normalizer,
    SentenceTokenizer,
    Stemmer,
    TokenSplitter,
    WordTokenizer,
    sent_tokenize,
    word_tokenize,
)
```

## 2. Side-by-side reference

| Task | Hazm | Rishe (`rishe.compat`) | Rishe (native API) |
|---|---|---|---|
| Normalize | `Normalizer().normalize("مي كنم")` | `Normalizer().normalize("مي كنم")` | `rishe.normalize("مي كنم")` |
| Word tokenize | `WordTokenizer().tokenize("رفته است")` | `WordTokenizer().tokenize("رفته است")` → `['رفته_است']` | `rishe.tokenize("رفته است", join_verb_parts=True)` |
| Sentence split | `SentenceTokenizer().tokenize("یک. دو.")` | `SentenceTokenizer().tokenize("یک. دو.")` | `rishe.sent_tokenize("یک. دو.")` |
| Lemmatize | `Lemmatizer().lemmatize("می‌روم")` | `Lemmatizer().lemmatize("می‌روم")` → `'رفت#رو'` | `rishe.lemmatize("می‌روم")` → `'رفت'` |
| Stem | `Stemmer().stem("کتاب‌ها")` | `Stemmer().stem("کتاب‌ها")` → `'کتاب'` | `rishe.stem("کتاب‌ها")` → `'کتاب'` |
| Split token | `TokenSplitter().split_token_words("بهش")` | `TokenSplitter().split_token_words("بهش")` → `[('به', 'او')]` | `rishe.pipeline().split_token("بهش")` → `['به', 'او']` |
| Informal text | `InformalNormalizer().normalize(text)` | *(use native API)* | `rishe.process(text).formal_text` |
| Full batch | Python loop over classes | Python loop over classes | `rishe.process_batch(texts)` (multi-threaded) |

When you need several outputs from the same text, `rishe.process(text)` runs
normalization, colloquial → formal rewriting, tokenization, lemmatization,
sentence splitting and ezafe detection in one pass:

```python
import rishe

doc = rishe.process("اون فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه.")
doc.normalized_text  # 'اون فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه.'
doc.formal_text      # 'آن فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
doc.tokens           # ['آن', 'فردا', 'می‌رود', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'می‌خواند', '.']
doc.lemmas           # ['آن', 'فردا', 'رفت', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'خواند', '.']
```

For large corpora, call `rishe.process_batch(texts)` instead of a Python loop
(~6× faster on 12 threads).

## 3. Differences that will bite

- **Lemma format (`رفت#رو` vs `رفت`).** `rishe.compat.Lemmatizer().lemmatize("می‌روم")`
  returns `'رفت#رو'` (Hazm style) by default, and supports `pos=` and
  `joined_verb_parts=False`. The native `rishe.lemmatize("می‌روم")` and
  `doc.lemmas` return only the Universal Dependencies past stem (`'رفت'`).
- **Pre-normalization and `join_verb_parts`.** `WordTokenizer().tokenize(text)`
  and `rishe.compat.word_tokenize(text)` normalize before tokenizing and join
  verb parts by default (`'رفته است'` → `['رفته_است']`), matching Hazm. The
  native `rishe.tokenize(text)` returns raw surface tokens without normalizing
  and defaults `join_verb_parts=False`.
- **No custom lexicon files.** Rishe compiles its lexicons into the binary.
  Passing `words_file=` or `verbs_file=` to `WordTokenizer`, `Lemmatizer`, or
  `Stemmer` raises `NotImplementedError` instead of being silently ignored.
- **Strict `Normalizer` flags.** `unicodes_replacement=False`, and
  `seperate_mi=False` while `correct_spacing=True`, raise `NotImplementedError`.
  If you need stage-by-stage control, use `rishe.normalize(text, stages=[...])`
  (see [api.md](api.md)).
- **Normalizer output is close, not byte-identical.** Hazm applies a larger set
  of spacing/style heuristics. Diff your downstream regexes or hashes if you
  depend on exact Hazm whitespace.
- **POS, NER, parsing, and embeddings are optional packs.** They are not in
  `rishe.compat` and are not bundled in the base wheel. Pull only what you need
  and pass the cached path to `Pipeline` or `Embeddings`:

```bash
rishe hub pull pos-compact
rishe hub pull ner-compact
rishe hub pull depparse-compact
rishe hub pull rishe-embed-fa-300-v2
```

```python
from rishe import Embeddings, Pipeline, hub

pipe = Pipeline(
    pos_pack=hub.path("pos-compact"),
    ner_pack=hub.path("ner-compact"),
)
pipe.pos("کتاب‌های خوب را به دوستانم می‌دهم.")
pipe.ner("علی دیروز از تهران به دانشگاه شریف رفت.")

emb = Embeddings(hub.path("rishe-embed-fa-300-v2"))
emb.similarity("کتاب", "تهران")
```

See [compat.md](compat.md) for the full compatibility matrix and
[MODEL_BENCHMARKS.md](MODEL_BENCHMARKS.md) for pack scores.

## 4. Benchmarks vs. Hazm

Measured on full Universal Dependencies Persian test sets (no subsampling,
instances reused across calls). Note: Rishe's lexicons derive from Hazm's data
files, so the lemma comparison is not independent.

| Metric | Rishe | Hazm | Notes |
|---|---|---|---|
| UD-Seraji token F1 (600 sents) | **1.0000** | 0.9810 | surface tokens |
| UD-PerDT token F1 (1,455 sents) | **0.9989** | 0.9609 | surface tokens |
| UD-Seraji lemma accuracy (16,021 words) | **0.9557** | 0.9048 | gold tokens in isolation |
| UD-PerDT lemma accuracy (24,131 words) | **0.9640** | 0.9009 | gold tokens in isolation |
| Normalize speed (1,000 PerDT sents) | **0.0012 ms/sent** | 0.0958 ms/sent | ~80× faster |
| Tokenize speed (1,000 PerDT sents) | **0.0041 ms/sent** | 0.0057 ms/sent | ~1.4× faster |

Reproduce from the repository:

```bash
pip install rishe hazm shekar conllu
python scripts/benchmark.py   # head-to-head accuracy + speed
python scripts/accuracy.py    # Rishe UD accuracy check (no hazm/shekar needed)
```

Full methodology and caveats live in [BENCHMARKS.md](BENCHMARKS.md). If you hit
a word that migrates or lemmatizes wrong, file it with the
[wrong-output form](https://github.com/MahdiAlikhah/rishe/issues/new?template=wrong-output.yml).
