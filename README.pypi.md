<p align="center">
  <img src="https://raw.githubusercontent.com/MahdiAlikhah/rishe/main/docs/banner.jpg" alt="Rishe: fast Persian NLP" width="100%">
</p>

# Rishe (ریشه)

**Persian (Farsi) NLP in one small install: one package, no dependencies, no model
download.** Normalization, tokenization, lemmatization, colloquial → formal
rewriting, spell correction, Jalali dates and more, on a Rust core.

<p align="center">
  <a href="https://pepy.tech/projects/rishe">
    <img src="https://static.pepy.tech/personalized-badge/rishe?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads">
  </a>
</p>

[Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe) · [Migrating from Hazm](https://github.com/MahdiAlikhah/rishe/blob/main/docs/migrating-from-hazm.md) · [Persian README](https://github.com/MahdiAlikhah/rishe/blob/main/README.fa.md)

## Install

```bash
pip install rishe
```

No compiler, NumPy, ONNX Runtime or lexicon files. Wheels for CPython 3.9 – 3.14:
Linux (x86_64 and arm64, glibc and musl), macOS (Intel and Apple
Silicon) and Windows x86_64. On 3.8 or older `pip` stops with `No matching
distribution found`; there is no wheel for it. Free-threaded CPython (`3.13t`,
`3.14t`) and PyPy are not supported. Building from a source release needs
Rust 1.91.

## Quickstart

```python
import rishe

rishe.normalize("مي كنم")                     # 'می‌کنم'
rishe.tokenize("سلام دنیا")                    # ['سلام', 'دنیا']
rishe.lemmatize("می‌روم")                      # 'رفت'

text = "اون گفت فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه."
rishe.process(text).tokens                     # normalized tokens, see below
rishe.process(text).formal_text                # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

`normalize`, `tokenize` and `lemmatize` are single steps: no object needed.
`process` runs the whole pipeline in one call — normalization, colloquial →
formal rewriting, tokenization, lemmatization, sentence splitting and ezafe —
and returns a result object with all of those fields. Bind it once when you need
more than one field from the same run:

```python
doc = rishe.process(text)
doc.tokens        # ['آن', 'گفت', 'فردا', 'می‌رود', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'می‌خواند', '.']
doc.lemmas        # ['آن', 'گفت', 'فردا', 'رفت', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'خواند', '.']
doc.formal_text   # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

Other single steps are module-level calls as well: `rishe.sent_tokenize`,
`rishe.tokenize_spans`, `rishe.mask`, `rishe.keywords`, `rishe.stem`. All of
them share one default pipeline, created on first use. `Pipeline(...)` remains
for configuration (model packs, normalizer flags) and for the methods that have
no module-level function, such as `conjugate`, `rake`, `textrank` and
`spell_correct`.

## Which call does what

Everything here works right after `pip install rishe`, offline.

| Task | Call | Result |
|---|---|---|
| Normalize text | `rishe.normalize("مي كنم")` | `'می‌کنم'` |
| Split words | `rishe.tokenize("کتاب‌ها را خواندم.")` | `['کتاب‌ها', 'را', 'خواندم', '.']` |
| Split sentences | `rishe.sent_tokenize("یک. دو! سه؟")` | `['یک.', 'دو!', 'سه؟']` |
| Lemmatize | `rishe.lemmatize("می‌روم")` | `'رفت'` |
| Stem | `rishe.stem("کتاب‌ها")` | `'کتاب'` |
| Colloquial → formal | `rishe.process("می‌ره کتابخونه").formal_text` | `'می‌رود کتابخانه'` |
| Mask emails, links and more | `rishe.mask("ایمیل: info@rishe.dev", ["email"])` | `'ایمیل: <EMAIL>'` |
| Parse a Jalali date | `rishe.parse_date("۱۲ مرداد ۱۴۰۲").iso` | `'2023-08-03'` |
| Conjugate a verb | `rishe.pipeline().conjugate("رفت")["present"][0]` | `'می‌روم'` |
| Correct spelling | `rishe.pipeline().spell_correct("سسلام بر ششما")` | `'سلام بر شما'` |
| Everything at once | `rishe.process(text)` | `.tokens`, `.lemmas`, `.sentences`, `.formal_text` |

POS, NER, dependency parsing and embeddings need a one-time download with
`rishe hub pull`.

## How it compares

`pip install` into a fresh environment (Windows, Python 3.13, December 2026):

| | Rishe | Hazm 0.12.1 | Shekar 1.8.0 | DadmaTools 2.3.6 |
|---|---|---|---|---|
| Python versions | **3.9 – 3.14** | 3.12 – 3.13 | 3.11+ | 3.11 – 3.12 |
| Packages installed | **1** | 24 | 11 | 26 direct dependencies |
| Added on disk | **30 MB** | 54 MB | 123 MB | not measured |

Accuracy and single-thread speed on the UD Persian test sets:

| | Rishe | Hazm 0.12.1 | Shekar 1.8.0 |
|---|---|---|---|
| Token F1, Seraji / PerDT | **1.0000** / **0.9989** | 0.9810 / 0.9609 | 0.9992 / 0.9976 |
| Lemma accuracy, Seraji / PerDT | **0.9557** / **0.9642** | 0.9048 / 0.9009 | 0.8037 / 0.8105 |
| Normalize, ms per sentence | **0.0018** | 0.1019 | 0.1000 |
| Tokenize, ms per sentence | 0.0043 | 0.0058 | 0.0043 |

Rishe's lexicons derive from Hazm's data files, so the lemma comparison with Hazm
is not independent. Method, caveats and the script that reproduces these numbers:
[benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/BENCHMARKS.md).

**When something else fits better:** DadmaTools for constituency parsing, Shekar
or DadmaTools for sentiment analysis. Rishe has neither. Shekar's POS tagger also scored
higher on PerDT (97.39 against 96.80, Shekar 1.7.0), while Rishe's scored higher on Seraji
(94.89 against 82.50); see the [model benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_BENCHMARKS.md). Rishe does
not support PyPy or free-threaded CPython.

## Class-based API

The drop-in class API lives in `rishe.compat` (the same classes are exported
from the package root):

```python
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

Normalizer().normalize("مي كنم")             # 'می‌کنم'
WordTokenizer().tokenize("رفته است")         # ['رفته_است']
SentenceTokenizer().tokenize("یک. دو.")
Lemmatizer().lemmatize("می‌روم")              # 'رفت#رو'
Stemmer().stem("کتاب‌ها")                    # 'کتاب'
TokenSplitter().split_token_words("بهش")     # [('به', 'او')]

word_tokenize("رفته است")                    # ['رفته_است']
sent_tokenize("یک. دو.")
```

No lexicon paths are needed: the classes use Rishe's compiled-in lexicons.
`WordTokenizer` accepts the same options as the pipeline tokenizer
(`join_verb_parts`, `replace_emails`, `replace_links`, and so on).

## Features

- Normalization, tokenization, sentence splitting and lemmatization.
- Stemming, conjugation, inflection, clitic splitting, spell correction,
  stopwords and ezafe detection.
- Jalali date parsing, formatting and Gregorian conversion.
- Static fastText/word2vec embeddings with sentence pooling.
- Drop-in class API (`rishe.compat`): `Normalizer`, `WordTokenizer`,
  `SentenceTokenizer`, `Lemmatizer`, `Stemmer` and `TokenSplitter`.
- Optional POS, NER, learned ezafe and dependency-parsing model packs.

## Feature tour

### Morphology and utilities

```python
import rishe
pipe = rishe.pipeline()   # the shared default; Pipeline(...) for packs and flags
pipe.stem("کتاب‌ها")                      # 'کتاب'
pipe.conjugate("رفت")["present"][:3]      # ['می‌روم', 'می‌روی', 'می‌رود']
pipe.comparative("بزرگ")                  # 'بزرگ‌تر'
pipe.superlative("بزرگ")                  # 'بزرگ‌ترین'
pipe.plural("کتاب")                       # 'کتاب‌ها'
pipe.possessive("خانه", 0)                # 'خانه‌ام'
pipe.split_token("بهش")                   # ['به', 'او']
pipe.spell_correct("سسلام بر ششما")       # 'سلام بر شما'
pipe.tokenize_spans("سلام دنیا")          # [('سلام', 0, 4), ('دنیا', 5, 9)]
```

### Normalization and masking

`normalize(text, stages=[...])` applies individual operators in the order you
list them; `mask(text, maskers=[...])` removes or masks URLs, emails, mentions,
hashtags, HTML, digits, diacritics, punctuation, stopwords, offensive words and
non-Persian text.

```python
pipe.normalize("﷽ 1𝟮3٤٥⓺", stages=["arabic_unicode", "digits"])
# 'بسم الله الرحمن الرحیم ۱۲۳۴۵۶'

pipe.mask("سلام @user، به https://rishe.dev یا info@rishe.dev بنویس.",
          maskers=["url", "email", "mention"])
# 'سلام  ، به <URL> یا <EMAIL> بنویس.'
```

### Utilities, keywords and transliteration

```python
pipe.number_to_words(1404)                 # 'یک هزار و چهارصد و چهار'
pipe.ngrams("این یک متن", 1, 2)             # ['این', 'یک', 'متن', 'این یک', 'یک متن']
pipe.persianize("فایل را با کامپیوتر باز کن")  # 'پرونده را با رایانه باز کن'
pipe.rake(text, n=5)
pipe.textrank(text, n=5)
pipe.to_tajik("خانه")                      # 'хона'
pipe.to_persian("хона")                    # 'خانه'
```

`keyboard_noise`, `ocr_noise` and `whitespace_noise` add reproducible typing, OCR
and spacing noise; pass `seed=` for deterministic output.

### Jalali dates

```python
from rishe import JalaliDate, parse_date

date = parse_date("۱۲ مرداد ۱۴۰۲")        # JalaliDate(1402, 5, 12)
date.iso                                   # '2023-08-03'
date.to_gregorian()                        # (2023, 8, 3)
date.format_persian()                      # '۱۲ مرداد ۱۴۰۲'

JalaliDate.from_gregorian(2023, 8, 3)      # JalaliDate(1402, 5, 12)
```

### Tokenizer options

```python
pipe.tokenize("رفته است", join_verb_parts=True)   # ['رفته_است']
pipe.tokenize("info@a.co", replace_emails=True)   # ['EMAIL']
```

Options include `join_verb_parts`, `join_abbreviations`, `separate_emoji`,
`replace_links`, `replace_ids`, `replace_emails`, `replace_numbers` and
`replace_hashtags`.

### Corpora

The readers parse CoNLL-U, PEYMA and one-sentence-per-line text. No corpus is
included, so point the path at your own file:

```python
from rishe import ConlluReader, PeymaReader, PlainTextReader

for sentence in ConlluReader("fa_perdt-ud-test.conllu"):
    print(sentence.text, sentence.tokens[0].lemma)
```

`ConlluReader` handles CoNLL-U, `PeymaReader` reads the PEYMA format and
`PlainTextReader` reads one sentence per line.

## Model packs

POS, NER, ezafe and dependency parsing are separate, checksum-verified
downloads. They run inside the package without ONNX Runtime or a Python ML
stack.

```bash
rishe hub pull pos-compact        # also ner-compact, ezafe-compact, depparse-compact
```

```python
from rishe import Pipeline, hub

pipe = Pipeline(pos_pack=hub.path("pos-compact"))
for token in pipe.pos("کتاب‌های خوب را به دوستانم می‌دهم."):
    print(token.text, token.tag, token.start, token.end)

pipe.ner_batch(["فیروزآبادی گفت.", "عربستان جای خوبی است."])
```

`Pipeline` takes `pos_pack=`, `ner_pack=`, `ezafe_pack=` and `depparse_pack=`,
and each has a `_batch` form. `TaggedToken` and `Entity` expose `text`, `tag` or
`label`, and character `start`/`end`; `Dependency` adds `head` (zero-based) and
`relation`. The lower-level `ModelPack` class handles one task directly.

## Embeddings

```bash
rishe hub pull rishe-embed-fa-300-v2   # 42 MB, checksum-verified
```

```python
from rishe import Embeddings, hub

emb = Embeddings(hub.path("rishe-embed-fa-300-v2"))
emb.dim, len(emb), emb.dtype           # 300, 68144, 'f16'
emb.similarity("کتاب", "خوب")           # cosine similarity
emb.sentence_similarity("این کتاب خوب است", "کتاب خوبی بود")
emb.most_similar("کتاب", 5)            # [(word, cosine), ...]
```

`rishe-embed-fa-300-v2` is the first-party model: 300 dimensions, 68,144 words,
trained on 150,000 Wikipedia articles. The hub serves the compact binary `.rvec`
file, which stores IEEE 754 binary16 values and decodes them back to `f32` on
load; the same matrix is also published as word2vec text, and `Embeddings`
accepts either file. The 0.9.x 30,000-article pack remains available as
`rishe-embed-fa-300`, and
[`hazm-fasttext-300`](https://huggingface.co/roshan-research/hazm-word-embedding)
is still downloadable as a larger external comparison model. The vectors are
CC BY-SA 4.0; see
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md).

## CLI

The `pos`, `ner`, `ezafe`, `depparse`, `similar` and `similarity` commands need a
model: pull the packs first (see [Model packs](#model-packs)), or pass `--model` /
`--pack` with a path. The rest work on a fresh install.

```bash
rishe normalize "مي كنم"
rishe tokenize "سلام دنیا" --json
rishe pos "کتاب‌های خوب را به دوستانم می‌دهم."
rishe ner --json "سرلشگر فیروزآبادی به پادشاه عربستان گفت."
rishe ezafe "کتابخانه مرکزی دانشگاه شریف"
rishe depparse --pack path/to/depparse "کتاب‌های خوب را به دوستانم می‌دهم."
rishe similar کتاب --top 5
rishe similarity کتاب خوب
rishe hub info pos-compact
rishe hub verify pos-compact
rishe hub remove pos-compact
```

## Docs

- [API](https://github.com/MahdiAlikhah/rishe/blob/main/docs/api.md)
- [CLI](https://github.com/MahdiAlikhah/rishe/blob/main/docs/cli.md)
- [Drop-in classes](https://github.com/MahdiAlikhah/rishe/blob/main/docs/compat.md)
- [Migrating from Hazm](https://github.com/MahdiAlikhah/rishe/blob/main/docs/migrating-from-hazm.md)
- [Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe)
- [Exit codes](https://github.com/MahdiAlikhah/rishe/blob/main/docs/errors.md)
- [Serve protocol](https://github.com/MahdiAlikhah/rishe/blob/main/docs/serve-schema.md)
- [Stability](https://github.com/MahdiAlikhah/rishe/blob/main/docs/STABILITY.md)
- [Benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/BENCHMARKS.md)
- [Model-pack benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_BENCHMARKS.md)
- [Model cards](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_CARDS.md)
- [Embeddings](https://github.com/MahdiAlikhah/rishe/blob/main/docs/embeddings.md)
- [Documentation index](https://github.com/MahdiAlikhah/rishe/blob/main/docs/index.md)
- [GitHub repository](https://github.com/MahdiAlikhah/rishe)

## License

Dual-licensed under
[Apache-2.0](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-APACHE) or
[MIT](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-MIT), at your
option. Lexicon attributions are in
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md).
The compiled-in lexicon includes 499 lemma rows derived from Universal Dependencies
treebanks, which are CC BY-SA 4.0.

The code license does not cover downloaded model weights. The
`rishe-embed-fa-300-v2` vectors are released under CC BY-SA 4.0, and each
optional task pack carries its own terms; see
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md).

Built by Mahdi Alikhah.
