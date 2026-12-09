<p align="center">
  <img src="https://raw.githubusercontent.com/MahdiAlikhah/rishe/main/docs/banner.jpg" alt="Rishe: fast Persian NLP and morphology" width="100%">
</p>

# Rishe (ریشه)

**Fast Persian NLP and morphology, built in Rust.**

<p align="center">
  <a href="https://pypi.org/project/rishe/"><img src="https://img.shields.io/pypi/pyversions/rishe" alt="Supported Python versions"></a>
  <a href="https://pepy.tech/projects/rishe"><img src="https://static.pepy.tech/personalized-badge/rishe?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" alt="PyPI Downloads"></a>
  <a href="#license"><img src="https://img.shields.io/crates/l/rishe" alt="License: MIT OR Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/MahdiAlikhah/rishe">Live Demo</a> ·
  <a href="docs/migrating-from-hazm.md">Migrating from Hazm</a> ·
  <a href="README.fa.md">فارسی</a> ·
  <a href="README.pypi.md">Python</a> ·
  <a href="README.crates.md">Rust</a>
</p>

Rishe turns raw Persian text into clean, structured data: normalized text,
tokens, sentences, lemmas, ezafe markers, stems, verb forms, spell suggestions
and optional POS/NER tags or dependency trees. One engine, prebuilt Python
wheels and a Rust crate.

## Choose your entry point

- **Python** — `pip install rishe` (CPython 3.9 – 3.14, no Python dependencies).
  Read [README.pypi.md](README.pypi.md) or the [PyPI page](https://pypi.org/project/rishe/).
- **Rust** — `cargo add rishe` (Rust 1.88+; model packs need 1.91), or
  `cargo install rishe` for the CLI. Read [README.crates.md](README.crates.md)
  or the [crates.io page](https://crates.io/crates/rishe).

## Quick start

```python
import rishe

rishe.normalize("مي كنم")                     # 'می‌کنم'
rishe.tokenize("سلام دنیا")                    # ['سلام', 'دنیا']
rishe.lemmatize("می‌روم")                      # 'رفت'

text = "اون گفت فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه."
rishe.process(text).tokens                     # ['آن', 'گفت', 'فردا', 'می‌رود', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'می‌خواند', '.']
rishe.process(text).formal_text                # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

`normalize`, `tokenize` and `lemmatize` are single steps: no object needed.
`process` runs the whole pipeline in one call — normalization, colloquial →
formal rewriting, tokenization, lemmatization, sentence splitting and ezafe —
and returns a result object with all of those fields:

```python
doc = rishe.process(text)   # one run, every field
doc.lemmas                  # ['آن', 'گفت', 'فردا', 'رفت', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'خواند', '.']
```

`Pipeline(...)` is not required for any of this. It stays for configuration
(model packs, normalizer flags) and for the methods that have no module-level
function.

More Python usage is in [README.pypi.md](README.pypi.md); the Rust API is in
[README.crates.md](README.crates.md). Persian readers can start with
[README.fa.md](README.fa.md).

## What it does

- Normalization, word/sentence tokenization, lemmatization, stemming, verb
  conjugation and inflection.
- Colloquial → formal rewriting, clitic splitting, spell correction, stopword
  removal, ezafe detection and Jalali date parsing.
- Static fastText/word2vec embeddings, loaded and pooled in-process.
- Optional POS, NER, learned ezafe and dependency-parsing packs, downloaded
  separately and run without ONNX Runtime or a Python ML stack.
- Drop-in class API (`rishe.compat`): `Normalizer`, `WordTokenizer`,
  `SentenceTokenizer`, `Lemmatizer`, `Stemmer` and `TokenSplitter`, no lexicon
  files and no Python dependencies.

## Embeddings and semantic search

A 300-dimensional static word-vector pack, a small multilingual encoder for
retrieval, and a cross-encoder reranker — each an optional download, so the base
install stays model-free. `sentence_similarity` compares mean vectors,
`alignment_similarity` matches words across the two texts, and a cross-encoder
orders a shortlist where one vector cannot. The prose, costs and measured limits
are in [docs/embeddings.md](docs/embeddings.md).

```bash
rishe hub pull rishe-embed-fa-300-v2   # 42 MB, checksum-verified
```

```python
from rishe import Embeddings, hub

vectors = Embeddings(hub.path("rishe-embed-fa-300-v2"))
vectors.most_similar("کتاب", 5)
vectors.sentence_similarity("این کتاب خوب است", "کتاب خوبی بود")
```
## Architecture

- **Rust core** — normalization, tokenization, morphology, embedding math and
  the optional pack runtime.
- **Python interface** — abi3 wheels over the same core; no Python runtime
  dependencies.
- **Optional model packs** — POS, NER, ezafe and dependency parsing are
  separate downloads; the base install stays model-free.

## Performance & benchmarks

The core, feature and model-pack benchmarks live in the docs:

[Core engine](docs/BENCHMARKS.md) · [Feature comparisons](docs/FEATURE_BENCHMARKS.md) · [Model packs](docs/MODEL_BENCHMARKS.md) · [Model cards](docs/MODEL_CARDS.md)

## Docs

- [API](docs/api.md) · [CLI](docs/cli.md) · [Drop-in classes](docs/compat.md) · [Migrating from Hazm](docs/migrating-from-hazm.md)
- [Exit codes](docs/errors.md) · [Serve protocol](docs/serve-schema.md) · [Stability](docs/STABILITY.md)
- [Embeddings](docs/embeddings.md) · [Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe) · [Documentation index](docs/index.md)

## Feedback

Bug reports and [wrong-output reports](https://github.com/MahdiAlikhah/rishe/issues/new?template=wrong-output.yml) are welcome; pull requests are not accepted.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
Lexicon attributions are in [NOTICE.md](NOTICE.md).

The code license does not cover downloaded model weights: the
`rishe-embed-fa-300-v2` vectors are released under CC BY-SA 4.0, and each
optional task pack carries its own terms. See [NOTICE.md](NOTICE.md).

Built by Mahdi Alikhah.

