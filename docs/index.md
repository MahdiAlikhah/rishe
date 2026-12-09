# Rishe (ریشه)

Fast Persian NLP and morphology, built in Rust. One call gives you normalized
text, tokens, lemmas, sentences, ezafe markers and a formal rewrite of colloquial
writing; morphology utilities (stemming, conjugation, inflection, token
splitting, spell correction, stopwords) and static word/sentence embeddings
live in the same core.

```bash
pip install rishe
```

```python
import rishe

rishe.normalize("مي كنم")        # 'می‌کنم'
rishe.tokenize("سلام دنیا")       # ['سلام', 'دنیا']
rishe.lemmatize("می‌روم")         # 'رفت'

text = "اون گفت فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه."
rishe.process(text).tokens       # ['آن', 'گفت', 'فردا', 'می‌رود', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'می‌خواند', '.']
rishe.process(text).formal_text  # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

See the [README](https://github.com/MahdiAlikhah/rishe) for the full feature
list, the [Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe), the [CLI](cli.md) for command-line usage, the [API](api.md) reference, the
[drop-in classes](compat.md) for the classic class API, the
[Hazm migration guide](migrating-from-hazm.md), the
[embeddings and semantic search](embeddings.md) guide, and the
[benchmarks](BENCHMARKS.md) for comparisons with Hazm and Shekar. Model cards for
the embedding packs and the dependency parser are in
[MODEL_CARDS.md](MODEL_CARDS.md).

The error and exit-code contract is in [errors.md](errors.md), the `serve`
JSON-lines protocol in [serve-schema.md](serve-schema.md), and what the version
number means in [STABILITY.md](STABILITY.md).

The bundled lexicons are generated, not edited: `scripts/extract_lexicons.py`
rebuilds `data/*.tsv` from Hazm's data files and re-applies the UD train lemma
pairs, which `scripts/extract_lemma_pairs.py` holds in `data/nouns.tsv` on its
own. Both are maintainer tools — the UD pairs download ~600 MB into the
gitignored `data/corpora/`, and nothing they fetch ships in a wheel or a crate.
Their attribution is in `NOTICE.md`.
