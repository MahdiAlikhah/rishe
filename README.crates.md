<p align="center">
  <img src="https://raw.githubusercontent.com/MahdiAlikhah/rishe/main/docs/banner.jpg" alt="Rishe: fast Persian NLP" width="100%">
</p>

# Rishe (ریشه)

Fast Persian NLP and morphology for Rust.

[Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe) · [Persian README](https://github.com/MahdiAlikhah/rishe/blob/main/README.fa.md)

## Install

```bash
cargo add rishe
```

The default crate and the `python` feature build on Rust 1.88: older toolchains
stop at `icu_collections@2.4.0 requires rustc 1.88`. The optional `models`
feature adds POS, NER, ezafe and dependency-parsing pack inference and needs
Rust 1.91 (`tract@0.23.9`). The published Python package is built with
`models`, so building it from source needs 1.91 too. Newer stable toolchains work.

```bash
cargo install rishe
rishe normalize "مي كنم"
rishe date "۱۲ مرداد ۱۴۰۲"
```

The `rishe` binary covers normalization, tokenization, lemmatization, masking
and Jalali date parsing; add `--features models` for `pos`, `ner`, `ezafe` and
`depparse` with `--pack <dir>`.

Pack downloading and verification (`rishe hub pull`, `rishe hub verify`) lives
behind the `hub` feature, which is on by default. A library that never fetches a pack can
build without `ureq` and `sha2`:

```toml
rishe = { version = "1.0", default-features = false }
```

## What you get

- `Pipeline`: normalization, tokenization, sentence splitting, lemmatization,
  ezafe marking, formal rewrites and batch processing.
- Morphology methods: stemming, conjugation, inflection, clitic splitting,
  spell correction and stopword helpers.
- Normalization and masking stages, key-phrase extraction, transliteration,
  augmentation, Jalali date parsing and number/utility helpers.
- Static fastText/word2vec embeddings, loaded once and shared read-only.
- Optional POS, NER, learned ezafe and dependency-parsing model packs.

The individual engines, the pack runtime and the hub are public modules too:
`normalizer`, `tokenizer`, `word_tokenizer`, `sbd`, `ezafe`, `morphology`,
`conjugation`, `inflector`, `stemmer`, `spell`, `stopwords`, `keywords`,
`transliterate`, `augment`, `dates`, `utilities`, `embeddings`, `colloquial`,
`detokenizer`, `hub`, `maskers`, `models`, `normalize_ops` and
`token_splitter`.

## Quickstart

```rust
use rishe::Pipeline;

let pipe = Pipeline::create(true, true, true);
let doc = pipe.process("کتاب‌های خوب را به دوستانم می‌دهم.");
println!("{:?}", doc.tokens);
println!("{}", pipe.stem("کتاب‌ها"));
println!("{}", pipe.spell_correct("سسلام بر ششما"));
```

The `Pipeline` exposes the same utilities directly (`normalize_with`, `mask`,
`tokenize`, `lemmatize_verb`, `stem`, `conjugate`, `spell_suggest`, `rake`,
`textrank`, `ngrams` and `process_batch` among them); every signature is on
[docs.rs](https://docs.rs/rishe). Sentence splitting lives in
`rishe::sbd::SentenceSplitter`.

The Rust binary also has `hub` and `serve` commands, mirroring the Python CLI:

```bash
rishe hub pull depparse-compact
printf '%s\n' '{"command":"normalize","text":"مي كنم"}' | rishe serve
```

```rust
use rishe::sbd::SentenceSplitter;
use rishe::word_tokenizer::WordTokenizerOptions;
use rishe::Pipeline;

let pipe = Pipeline::create(true, true, true);
let text = "کتاب‌های خوب را به دوستانم می‌دهم.";

let normalized = pipe
    .normalize_with("سلام ۱۲۳", &["digits".to_string()])
    .unwrap();
let masked = pipe
    .mask("info@a.co", &["email".to_string()], None)
    .unwrap();

let tokens: Vec<String> = pipe.tokenize(text, &WordTokenizerOptions::default());
let joined: Vec<String> = pipe.tokenize(
    "رفته است",
    &WordTokenizerOptions {
        join_verb_parts: true,
        ..Default::default()
    },
);
let byte_spans = pipe.tokenize_spans(text);       // (token, byte_start, byte_end)
let char_spans = pipe.tokenize_char_spans(text);   // (token, char_start, char_end)
let conjugation = pipe.conjugate("رفت");           // Option<Conjugation>
let docs = pipe.process_batch(&["یک متن".to_string(), "متن دیگر".to_string()]);
let sentences = SentenceSplitter::split(text);
```

## Model packs

```bash
cargo add rishe --features models
```

Download a pack from
[MahdiAlikhah/rishe-models](https://huggingface.co/MahdiAlikhah/rishe-models),
then load it into a `Pipeline`; each pack gets a `pos`/`ner`/`ezafe`/`depparse`
method and a `_batch` form:

```rust
let mut pipe = rishe::Pipeline::create(true, true, true);
pipe.load_pack("pos", "path/to/pos").expect("load pos");

for token in pipe.pos("کتاب‌های خوب را به دوستانم می‌دهم.").expect("pos") {
    println!("{}\t{}\t{}..{}", token.text, token.tag, token.start, token.end);
}

let batch = pipe
    .pos_batch(&["کتاب‌های خوب".to_string(), "خوب است".to_string()])
    .expect("batch");
```

`TaggedToken` exposes `text`, `tag` and character `start`/`end`; `Entity`
exposes `text`, `label` and `start`/`end`; `Dependency` replaces `tag`/`label`
with `head` (a zero-based word index or `None` for the root) and `relation`. The
lower-level `rishe::models::ModelPack` handles one task directly.

The packs are ONNX files run through tract. No ONNX Runtime install is
required. The default build uses tract's CPU runtime; optional GPU features
are available as `cuda` (CUDA 13) and `metal` (macOS):

```bash
cargo install rishe --features models,cuda
cargo install rishe --features models,metal
```

## Embeddings

Static fastText/word2vec embeddings are available through
`rishe::embeddings::Embeddings`; the model is loaded once and shared read-only.
The first-party pack is `rishe hub pull rishe-embed-fa-300-v2` (CC BY-SA 4.0).
`Embeddings::load` accepts word2vec text and the compact binary `.rvec` format
(`f32` or `f16` payloads are detected from the header and decoded on load), and
`Embeddings::save` writes either width. `rishe convert model.vec model.rvec`
does the same from the command line.

```rust
let embeddings = rishe::embeddings::Embeddings::load("path/to/model.vec")
    .expect("load embeddings");
println!("{:?}", embeddings.vector("کتاب"));
println!("{}", embeddings.sentence_similarity("این کتاب خوب است", "این کتاب بد است"));
```

## Docs

- [docs.rs](https://docs.rs/rishe)
- [Live Demo](https://huggingface.co/spaces/MahdiAlikhah/rishe)
- [Benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/BENCHMARKS.md)
- [Model-pack benchmarks](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_BENCHMARKS.md)
- [Model cards](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_CARDS.md)
- [Exit codes](https://github.com/MahdiAlikhah/rishe/blob/main/docs/errors.md)
- [Serve protocol](https://github.com/MahdiAlikhah/rishe/blob/main/docs/serve-schema.md)
- [Stability](https://github.com/MahdiAlikhah/rishe/blob/main/docs/STABILITY.md)
- [Embeddings](https://github.com/MahdiAlikhah/rishe/blob/main/docs/embeddings.md)
- [Documentation index](https://github.com/MahdiAlikhah/rishe/blob/main/docs/index.md)
- [GitHub repository](https://github.com/MahdiAlikhah/rishe)

## License

Dual-licensed under
[Apache-2.0](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-APACHE) or
[MIT](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-MIT), at your
option. Lexicon attributions are in
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md).

The code license does not cover downloaded model weights. The
`rishe-embed-fa-300-v2` vectors are released under CC BY-SA 4.0, and each
optional task pack carries its own terms; see
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md).

Built by Mahdi Alikhah.
