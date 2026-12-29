//! Persian NLP engine: normalization, tokenization, morphology, dates and model inference.

#![deny(missing_docs)]

/// Seeded keyboard, OCR and whitespace noise for training data.
pub mod augment;
/// Colloquial-to-formal word expansion.
pub mod colloquial;
/// Verb conjugation from past and present stems.
pub mod conjugation;
pub mod dates;

pub use dates::Jalali as JalaliDate;
/// The `rishe` command line, run by the binary and the Python console script.
#[cfg(feature = "hub")]
pub mod cli;
/// Joining tokens back into readable text.
pub mod detokenizer;
/// Read-only word and sentence embeddings from a memory-mapped vector file.
pub mod embeddings;
/// Rule-based ezafe marker prediction.
pub mod ezafe;
/// Model hub: cache paths, downloads and checksum verification.
#[cfg(feature = "hub")]
pub mod hub;
/// Comparative, superlative, plural and possessive inflection.
pub mod inflector;
/// RAKE and TextRank keyword extraction.
pub mod keywords;
/// Masking of URLs, emails, IDs, numbers and stopwords.
pub mod maskers;
/// ONNX model packs for POS, NER, ezafe and dependency parsing.
#[cfg(feature = "models")]
pub mod models;
/// Lemma, verb-root and noun-table lookups.
pub mod morphology;
/// Individual normalization operators and their registry.
pub mod normalize_ops;
/// Full normalization pipeline and its configuration.
pub mod normalizer;
/// Arabic presentation form to Persian letter table.
mod presentation;
/// Sentence boundary detection.
pub mod sbd;
/// Frequency-ranked spelling suggestions and correction.
pub mod spell;
/// Light stemmer built on the morphology tables.
pub mod stemmer;
/// Bundled Persian stopword list.
pub mod stopwords;
/// Splitting fused tokens into morphemes.
pub mod token_splitter;
/// Byte-offset tokenizer.
pub mod tokenizer;
/// Persian and Tajik script transliteration.
pub mod transliterate;
/// Number-to-words and Persian character utilities.
pub mod utilities;
/// Word-level tokenization options and post-processing.
pub mod word_tokenizer;

/// Largest `max_n` [`Pipeline::ngrams`] accepts.
///
/// The result is `max_n` windows over every token, so letting `max_n` track the
/// token count makes the output cubic in the input. Ten covers every practical
/// n-gram use and keeps the result linear in the text length.
pub(crate) const MAX_NGRAM: usize = 10;

use colloquial::{ColloquialConverter, ExpandedTokens};
use conjugation::Conjugation;
use ezafe::RuleBasedEzafe;
use inflector::Inflector;
use morphology::MorphologyEngine;
use normalizer::{Normalizer, NormalizerConfig};
use rayon::prelude::*;
use sbd::SentenceSplitter;
use spell::SpellChecker;
use std::borrow::Cow;
use stemmer::Stemmer;
use token_splitter::TokenSplitter;
use tokenizer::{TokenKind, Tokenizer};

/// Result of one pipeline pass; every vector is aligned with `tokens` except `sentences`.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "rishe._core")
)]
#[derive(Debug, Clone)]
pub struct ProcessedDoc {
    /// Input after normalization, or the input unchanged when normalization is off.
    pub normalized_text: String,
    /// `normalized_text` with each colloquial word replaced by its formal spelling.
    pub formal_text: String,
    /// Sentence strings; empty when the `sentences` stage is off.
    pub sentences: Vec<String>,
    /// Word and punctuation tokens after formalization.
    pub tokens: Vec<String>,
    /// Lemma per token; equals the token when lemmatization is off.
    pub lemmas: Vec<String>,
    /// One ezafe flag per token; empty when the ezafe stage is off.
    pub ezafe_markers: Vec<bool>,
}

/// Stage toggles for [`Pipeline::process_with`].
///
/// ```
/// use rishe::ProcessOptions;
///
/// let stages = ["normalize".to_string(), "sentences".to_string()];
/// let options = ProcessOptions::from_stages(&stages);
/// assert!(!options.lemmatize && options.sentences);
///
/// let unknown = ProcessOptions::from_stages_checked(&["bogus".to_string()]);
/// assert_eq!(unknown.unwrap_err(), "unknown process stage: bogus");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ProcessOptions {
    /// Run the normalizer before tokenizing.
    pub normalize: bool,
    /// Expand colloquial words to formal ones.
    pub formalize: bool,
    /// Compute a lemma for each word token.
    pub lemmatize: bool,
    /// Split the formal text into sentences.
    pub sentences: bool,
    /// Predict ezafe markers.
    pub ezafe: bool,
}

impl Default for ProcessOptions {
    fn default() -> Self {
        Self {
            normalize: true,
            formalize: true,
            lemmatize: true,
            sentences: true,
            ezafe: true,
        }
    }
}

impl ProcessOptions {
    /// Stage names [`ProcessOptions::from_stages`] understands, in pipeline order.
    pub const STAGES: [&'static str; 5] =
        ["normalize", "formalize", "lemmatize", "sentences", "ezafe"];

    /// Turn a list of stage names into flags. Unknown names are ignored here;
    /// a user-facing boundary should call [`ProcessOptions::from_stages_checked`].
    pub fn from_stages(stages: &[String]) -> Self {
        if stages.is_empty() {
            return Self::default();
        }
        let has = |name: &str| stages.iter().any(|stage| stage.as_str() == name);
        Self {
            normalize: has("normalize"),
            formalize: has("formalize"),
            lemmatize: has("lemmatize"),
            sentences: has("sentences"),
            ezafe: has("ezafe"),
        }
    }

    /// Like [`ProcessOptions::from_stages`], but an unknown stage name is an
    /// error instead of being ignored, so a typo cannot silently change the
    /// output. An empty list means every stage, the same as omitting `stages`.
    pub fn from_stages_checked(stages: &[String]) -> Result<Self, String> {
        match stages
            .iter()
            .find(|stage| !Self::STAGES.contains(&stage.as_str()))
        {
            Some(stage) => Err(format!("unknown process stage: {stage}")),
            None => Ok(Self::from_stages(stages)),
        }
    }
}

/// Reusable pipeline; build once and share, since model packs are loaded per instance.
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "rishe._core"))]
pub struct Pipeline {
    normalizer: Normalizer,
    morphology: MorphologyEngine,
    colloquial: ColloquialConverter,
    spell: SpellChecker,
    #[cfg(feature = "models")]
    pos: Option<models::ModelPack>,
    #[cfg(feature = "models")]
    ner: Option<models::ModelPack>,
    #[cfg(feature = "models")]
    ezafe: Option<models::ModelPack>,
    #[cfg(feature = "models")]
    depparse: Option<models::ModelPack>,
}

impl Pipeline {
    /// Build a pipeline with the given normalizer switches; model packs stay unloaded.
    ///
    /// ```
    /// use rishe::Pipeline;
    ///
    /// let ascii = Pipeline::create(false, false, false);
    /// let persian = Pipeline::create(true, true, true);
    /// assert_eq!(ascii.normalize_with("123", &[]).unwrap(), "123");
    /// assert_eq!(persian.normalize_with("123", &[]).unwrap(), "۱۲۳");
    /// ```
    pub fn create(unify_digits: bool, strip_diacritics: bool, fix_zwnj: bool) -> Self {
        let config = NormalizerConfig {
            unify_digits,
            strip_diacritics,
            fix_zwnj,
        };

        Self {
            normalizer: Normalizer::new(config),
            morphology: MorphologyEngine::new(),
            colloquial: ColloquialConverter::new(),
            spell: SpellChecker::new(),
            #[cfg(feature = "models")]
            pos: None,
            #[cfg(feature = "models")]
            ner: None,
            #[cfg(feature = "models")]
            ezafe: None,
            #[cfg(feature = "models")]
            depparse: None,
        }
    }

    /// Load a pack for `task` (`pos`, `ner`, `ezafe`, `depparse`), erroring when its
    /// task does not match.
    ///
    /// The pack may be single-task or merged. A merged pack holds several heads in
    /// one graph, and `task` picks which one to use.
    #[cfg(feature = "models")]
    pub fn load_pack(
        &mut self,
        task: &str,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), String> {
        let path = path.as_ref();
        let pack = models::ModelPack::load_task(path, Some(task))?;
        if pack.task() != task {
            return Err(format!(
                "pack at {} is {}, expected {task}",
                path.display(),
                pack.task()
            ));
        }
        match task {
            "pos" => self.pos = Some(pack),
            "ner" => self.ner = Some(pack),
            "ezafe" => self.ezafe = Some(pack),
            "depparse" => self.depparse = Some(pack),
            other => return Err(format!("unknown pack task: {other}")),
        }
        Ok(())
    }

    #[cfg(feature = "models")]
    fn pack(&self, task: &str) -> Result<&models::ModelPack, String> {
        match task {
            "pos" => self.pos.as_ref(),
            "ner" => self.ner.as_ref(),
            "ezafe" => self.ezafe.as_ref(),
            "depparse" => self.depparse.as_ref(),
            other => return Err(format!("unknown pack task: {other}")),
        }
        .ok_or_else(|| format!("{task} pack is not loaded"))
    }

    /// POS-tag `text` with the loaded `pos` pack; errors when it is not loaded.
    #[cfg(feature = "models")]
    pub fn pos(&self, text: &str) -> Result<Vec<models::TaggedToken>, String> {
        self.pack("pos")?.tags(text)
    }

    /// Extract entities with the loaded `ner` pack; errors when it is not loaded.
    #[cfg(feature = "models")]
    pub fn ner(&self, text: &str) -> Result<Vec<models::Entity>, String> {
        self.pack("ner")?.entities(text)
    }

    /// Predict ezafe tags with the loaded `ezafe` pack; errors when it is not loaded.
    #[cfg(feature = "models")]
    pub fn ezafe(&self, text: &str) -> Result<Vec<models::TaggedToken>, String> {
        self.pack("ezafe")?.tags(text)
    }

    /// POS-tag each text; output order matches input order.
    #[cfg(feature = "models")]
    pub fn pos_batch(&self, texts: &[String]) -> Result<Vec<Vec<models::TaggedToken>>, String> {
        self.pack("pos")?.tags_batch(texts)
    }

    /// Extract entities from each text; output order matches input order.
    #[cfg(feature = "models")]
    pub fn ner_batch(&self, texts: &[String]) -> Result<Vec<Vec<models::Entity>>, String> {
        self.pack("ner")?.entities_batch(texts)
    }

    /// Predict ezafe tags for each text; output order matches input order.
    #[cfg(feature = "models")]
    pub fn ezafe_batch(&self, texts: &[String]) -> Result<Vec<Vec<models::TaggedToken>>, String> {
        self.pack("ezafe")?.tags_batch(texts)
    }

    /// Parse dependencies with the loaded `depparse` pack; errors when it is not loaded.
    #[cfg(feature = "models")]
    pub fn depparse(&self, text: &str) -> Result<Vec<models::Dependency>, String> {
        self.pack("depparse")?.depparse(text)
    }

    /// Parse each text in parallel; output order matches input order.
    #[cfg(feature = "models")]
    pub fn depparse_batch(&self, texts: &[String]) -> Result<Vec<Vec<models::Dependency>>, String> {
        texts.par_iter().map(|text| self.depparse(text)).collect()
    }

    /// Run every stage with [`ProcessOptions::default`].
    ///
    /// ```
    /// use rishe::Pipeline;
    ///
    /// let nlp = Pipeline::create(true, true, true);
    /// let text = "من در سال 2026 به کتاب   ها نگاه مي كنم چون سرعتش بالاست!";
    /// let doc = nlp.process(text);
    /// assert_eq!(doc.formal_text, "من در سال ۲۰۲۶ به کتاب‌ها نگاه می‌کنم چون سرعتش بالا است!");
    /// assert_eq!(doc.tokens.len(), doc.lemmas.len());
    /// ```
    #[inline]
    pub fn process(&self, text: &str) -> ProcessedDoc {
        self.process_with(text, &ProcessOptions::default())
    }

    /// Run the selected stages; all vectors are aligned with `tokens` except `sentences`.
    pub fn process_with(&self, text: &str, opts: &ProcessOptions) -> ProcessedDoc {
        let norm_cow = if opts.normalize {
            self.normalizer.normalize(text)
        } else {
            Cow::Borrowed(text)
        };
        let raw_tokens = Tokenizer::tokenize(&norm_cow);

        let mut tokens = Vec::with_capacity(raw_tokens.len() + 4);
        let mut lemmas = Vec::with_capacity(raw_tokens.len() + 4);
        // Byte spans of the words whose formal spelling differs, so `formal_text`
        // can be built by replacing only those. Re-spacing every token would put
        // a space after each `:`, `/`, `-` and `@`, shredding a URL or a time that
        // `normalized_text` has right.
        let mut replacements: Vec<(usize, usize, String)> = Vec::new();

        for tok in raw_tokens {
            if tok.kind == TokenKind::Word && opts.formalize {
                let mut produced: Vec<String> = Vec::with_capacity(2);
                let mut push_token = |token: Cow<'_, str>| {
                    let lemma = if opts.lemmatize {
                        self.morphology.lemmatize(&token).into_owned()
                    } else {
                        token.to_string()
                    };
                    produced.push(token.to_string());
                    tokens.push(token.into_owned());
                    lemmas.push(lemma);
                };
                match self
                    .colloquial
                    .expand_and_formalize(tok.text, &self.morphology)
                {
                    ExpandedTokens::Single(formal_tok) => {
                        let fixed_tok = self.morphology.fix_spaceless_verb(&formal_tok);
                        push_token(fixed_tok);
                    }
                    ExpandedTokens::Pair(first, second) => {
                        push_token(first);
                        push_token(second);
                    }
                }
                // Record the respelling only when the text actually changed: a
                // token that is unchanged needs no replacement, and keeping
                // the list short keeps the rebuild cheap.
                let respelled = produced.join(" ");
                if respelled != tok.text {
                    replacements.push((tok.start, tok.end, respelled));
                }
            } else if tok.kind == TokenKind::Word && opts.lemmatize {
                lemmas.push(self.morphology.lemmatize(tok.text).into_owned());
                tokens.push(tok.text.to_string());
            } else {
                tokens.push(tok.text.to_string());
                lemmas.push(tok.text.to_string());
            }
        }

        // Rebuild from the normalized text, replacing only the words that were
        // respelled. That keeps every URL, e-mail, time and code span intact,
        // which re-spacing all the tokens could not.
        // With `formalize` off nothing is respelled, so this is the normalized text.
        let mut formal_text = String::with_capacity(norm_cow.len() + 16);
        let mut at = 0usize;
        for (start, end, replacement) in &replacements {
            formal_text.push_str(&norm_cow[at..*start]);
            formal_text.push_str(replacement);
            at = *end;
        }
        formal_text.push_str(&norm_cow[at..]);
        let sentences = if opts.sentences {
            // Split the normalized text, not `formal_text`: the detokenizer
            // joins tokens with spaces, so newlines are gone by then and
            // "a\nb" would be one sentence.
            SentenceSplitter::split(norm_cow.as_ref())
                .into_iter()
                .map(str::to_owned)
                .collect()
        } else {
            Vec::new()
        };

        let ezafe_markers = if opts.ezafe {
            RuleBasedEzafe::predict(&tokens, &self.morphology)
        } else {
            Vec::new()
        };

        ProcessedDoc {
            normalized_text: norm_cow.into_owned(),
            formal_text,
            sentences,
            tokens,
            lemmas,
            ezafe_markers,
        }
    }

    /// Run [`Pipeline::process`] over the texts in parallel, preserving input order.
    pub fn process_batch(&self, texts: &[String]) -> Vec<ProcessedDoc> {
        texts.par_iter().map(|t| self.process(t)).collect()
    }

    /// Normalize with an explicit, ordered list of operator names.
    ///
    /// ```
    /// use rishe::Pipeline;
    ///
    /// let nlp = Pipeline::create(true, true, true);
    /// let stages = ["digits".to_string()];
    /// assert_eq!(nlp.normalize_with("1𝟮3٤٥⓺", &stages).unwrap(), "۱۲۳۴۵۶");
    /// ```
    pub fn normalize_with(&self, text: &str, stages: &[String]) -> Result<String, String> {
        let mut ops = Vec::with_capacity(stages.len());
        for stage in stages {
            match normalize_ops::NormalizeOp::from_name(stage) {
                Some(op) => ops.push(op),
                None => return Err(format!("unknown normalize stage: {stage}")),
            }
        }
        if ops.is_empty() {
            return Ok(self.normalizer.normalize(text).into_owned());
        }
        let mut current = text.to_owned();
        for op in ops {
            // A stage that changed nothing hands back the same buffer; copying it
            // anyway doubles the work per stage.
            if let Cow::Owned(next) = normalize_ops::apply(&current, op, &self.morphology) {
                current = next;
            }
        }
        Ok(current)
    }

    /// Apply maskers in order; an unknown name is an error and `None` uses each
    /// masker's default placeholder.
    ///
    /// ```
    /// use rishe::Pipeline;
    ///
    /// let nlp = Pipeline::create(true, true, true);
    /// let maskers = ["url".to_string(), "email".to_string()];
    /// let masked = nlp.mask("به https://a.b و info@a.co ایمیل بزن", &maskers, None);
    /// assert_eq!(masked.unwrap(), "به <URL> و <EMAIL> ایمیل بزن");
    /// ```
    pub fn mask(
        &self,
        text: &str,
        maskers: &[String],
        mask_token: Option<&str>,
    ) -> Result<String, String> {
        let mut ops = Vec::with_capacity(maskers.len());
        for name in maskers {
            match maskers::MaskOp::from_name(name) {
                Some(op) => ops.push(op),
                None => return Err(format!("unknown masker: {name}")),
            }
        }
        Ok(maskers::apply_chain(text, &ops, mask_token))
    }

    /// Stem one word, falling back to the lemma when no noun suffix matches.
    ///
    /// ```
    /// use rishe::Pipeline;
    ///
    /// let nlp = Pipeline::create(true, true, true);
    /// assert_eq!(nlp.stem("کتاب‌ها"), "کتاب");
    /// ```
    pub fn stem(&self, word: &str) -> String {
        Stemmer::stem(word, &self.morphology).into_owned()
    }

    /// All forms of a known verb, or `None` when the verb is not in the table.
    pub fn conjugate(&self, verb: &str) -> Option<Conjugation> {
        self.morphology.conjugate(verb)
    }

    /// Lemma plus the present stem of the lemma when it is a verb.
    pub fn lemmatize_verb(&self, word: &str) -> (String, Option<String>) {
        let lemma = self.morphology.lemmatize(word).into_owned();
        let present = self.morphology.present_stem(&lemma).map(str::to_owned);
        (lemma, present)
    }

    /// Split one fused token into morphemes.
    pub fn split_token(&self, token: &str) -> Vec<String> {
        TokenSplitter::split(token, &self.morphology)
    }

    /// Normalized spelling suggestions for one word.
    pub fn spell_suggest(&self, word: &str, max: usize) -> Vec<String> {
        let normalized = self.normalizer.normalize(word);
        self.spell.suggest(&normalized, max)
    }

    /// Normalize then correct unknown words of three or more characters.
    pub fn spell_correct(&self, text: &str) -> String {
        // Per line: `detokenize` joins tokens with spaces, so correcting a whole
        // paragraph would collapse every line break into one space.
        //
        // Split on `\n` only. Testing for `\r` here would recurse forever on a lone
        // mid-string `\r` (`a\rb`): the split yields one line, `\r` survives
        // as a non-suffix, and the recursive call sees the same input again.
        if !text.contains('\n') {
            let normalized = self.normalizer.normalize(text);
            return self.spell.correct(&normalized);
        }
        let mut out = String::with_capacity(text.len());
        for (index, line) in text.split('\n').enumerate() {
            if index > 0 {
                out.push('\n');
            }
            // Keep a trailing `\r` so CRLF input round-trips.
            let (body, carriage) = match line.strip_suffix('\r') {
                Some(body) => (body, "\r"),
                None => (line, ""),
            };
            out.push_str(&self.spell_correct(body));
            out.push_str(carriage);
        }
        out
    }

    /// Comparative form of an adjective.
    pub fn comparative(&self, adj: &str) -> String {
        Inflector::comparative(adj)
    }

    /// Superlative form of an adjective.
    pub fn superlative(&self, adj: &str) -> String {
        Inflector::superlative(adj)
    }

    /// Plural form of a noun.
    pub fn plural(&self, noun: &str) -> String {
        Inflector::plural(noun)
    }

    /// Possessive form of a noun for person `0..=5`, or `None` when out of range.
    pub fn possessive(&self, noun: &str, person: usize) -> Option<String> {
        Inflector::possessive(noun, person)
    }

    /// Tokens with byte spans into `text`.
    pub fn tokenize_spans(&self, text: &str) -> Vec<(String, usize, usize)> {
        Tokenizer::tokenize(text)
            .into_iter()
            .map(|token| (token.text.to_owned(), token.start, token.end))
            .collect()
    }

    /// Tokens with character spans into `text`.
    pub fn tokenize_char_spans(&self, text: &str) -> Vec<(String, usize, usize)> {
        let mut byte_end = 0;
        let mut char_end = 0;
        Tokenizer::tokenize(text)
            .into_iter()
            .map(|token| {
                // Count the gap between tokens once, so this stays linear in `text`.
                let start = char_end + text[byte_end..token.start].chars().count();
                let end = start + token.text.chars().count();
                byte_end = token.end;
                char_end = end;
                (token.text.to_owned(), start, end)
            })
            .collect()
    }

    /// Tokenize into surface words. This does not normalize: call
    /// [`Pipeline::normalize_with`] with an empty stage list first (or use
    /// [`Pipeline::process`], which runs the whole pipeline including normalization).
    ///
    /// ```
    /// use rishe::{word_tokenizer::WordTokenizerOptions, Pipeline};
    ///
    /// let nlp = Pipeline::create(true, true, true);
    /// let options = WordTokenizerOptions::default();
    /// assert_eq!(nlp.tokenize("سلام دنیا", &options), ["سلام", "دنیا"]);
    /// ```
    pub fn tokenize(
        &self,
        text: &str,
        options: &word_tokenizer::WordTokenizerOptions,
    ) -> Vec<String> {
        let pre = word_tokenizer::apply_pre(text, options);
        let pre = if options.replace_numbers {
            Cow::Owned(word_tokenizer::replace_numbers(&pre))
        } else {
            Cow::Borrowed(pre.as_str())
        };
        let tokens: Vec<String> = Tokenizer::tokenize(pre.as_ref())
            .into_iter()
            .map(|token| token.text.to_owned())
            .collect();
        word_tokenizer::postprocess(tokens, options, &self.morphology)
    }

    /// Top `top_n` RAKE keywords of at most `max_length` words, after normalization.
    pub fn rake(&self, text: &str, top_n: usize, max_length: usize) -> Vec<String> {
        let normalized = self.normalizer.normalize(text);
        keywords::rake(&normalized, top_n, max_length)
    }

    /// Top `top_n` TextRank keywords within a `window`-token co-occurrence window,
    /// after normalization.
    pub fn textrank(
        &self,
        text: &str,
        top_n: usize,
        max_length: usize,
        window: usize,
    ) -> Vec<String> {
        let normalized = self.normalizer.normalize(text);
        keywords::textrank(&normalized, top_n, max_length, window)
    }

    /// All word n-grams for `min_n..=max_n` after normalization; errors when the
    /// range is empty or reversed, or when `max_n` is greater than 10.
    pub fn ngrams(&self, text: &str, min_n: usize, max_n: usize) -> Result<Vec<String>, String> {
        if min_n == 0 || max_n < min_n {
            return Err("ngram range must be (min, max) with 1 <= min <= max".to_string());
        }
        // The output is `max_n` windows over `tokens`, each holding up to
        // `max_n` tokens, so allowing `max_n` to track the token count makes the
        // result cubic in the input: a 2000-word text at `max_n = 2000` builds
        // 6.7 GB of strings. A fixed ceiling keeps the output linear in the
        // input. Refuse rather than clamp, so a caller never silently gets fewer
        // n-grams than it asked for.
        if max_n > MAX_NGRAM {
            return Err(format!("max_n must be at most {MAX_NGRAM}, got {max_n}"));
        }
        let normalized = self.normalizer.normalize(text);
        let tokens = self.tokenize(
            &normalized,
            &word_tokenizer::WordTokenizerOptions::default(),
        );
        let mut out = Vec::new();
        for n in min_n..=max_n {
            if n > tokens.len() {
                break;
            }
            out.extend(tokens.windows(n).map(|window| window.join(" ")));
        }
        Ok(out)
    }
}

#[cfg(feature = "python")]
mod py_bindings {
    #![allow(clippy::useless_conversion)]

    use super::*;
    use pyo3::prelude::*;
    use std::path::PathBuf;

    /// Read a count argument, mapping a value that is not a usable `usize` to
    /// `ValueError` as `docs/errors.md` promises.
    ///
    /// Declaring the parameter `usize` made Python's own conversion raise
    /// `OverflowError` for a negative count, which the contract never mentions and
    /// which is not a `ValueError`, so `except ValueError` around a bad count did
    /// not fire. `i128` carries every count a caller could plausibly pass; a value
    /// past even that is still `OverflowError` from the conversion itself.
    fn count(value: i128, name: &str) -> PyResult<usize> {
        usize::try_from(value).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{name} must be a non-negative integer that fits in a usize, got {value}"
            ))
        })
    }

    // The Python class is `dates::Jalali` itself (see `dates.rs`), so these
    // methods are the only place the two views meet: `to_gregorian` and
    // `from_gregorian` keep their Rust signatures and are renamed for Python.
    #[pymethods]
    impl dates::Jalali {
        /// Build a date from a Jalali year, month and day.
        #[new]
        pub fn py_new(year: i128, month: i128, day: i128) -> PyResult<Self> {
            let invalid = || {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "invalid Jalali date: {year}-{month}-{day}"
                ))
            };
            let year = i32::try_from(year).map_err(|_| invalid())?;
            let month = u8::try_from(month).map_err(|_| invalid())?;
            let day = u8::try_from(day).map_err(|_| invalid())?;
            Self::new(year, month, day).ok_or_else(invalid)
        }

        /// Parse a Jalali date out of text, or `None` when there is none.
        #[staticmethod]
        pub fn parse(text: &str) -> Option<Self> {
            dates::parse(text)
        }

        /// Convert a Gregorian year, month and day to a Jalali date.
        #[staticmethod]
        #[pyo3(name = "from_gregorian")]
        pub fn py_from_gregorian(year: i128, month: i128, day: i128) -> Option<Self> {
            let year = i32::try_from(year).ok()?;
            let month = u8::try_from(month).ok()?;
            let day = u8::try_from(day).ok()?;
            Self::from_gregorian(dates::Gregorian { year, month, day })
        }

        /// The ISO 8601 form of the matching Gregorian date.
        #[getter]
        pub fn iso(&self) -> Option<String> {
            self.to_iso()
        }

        /// The Gregorian year, month and day of this date.
        #[allow(clippy::wrong_self_convention)]
        #[pyo3(name = "to_gregorian")]
        pub fn py_to_gregorian(&self) -> Option<(i32, u8, u8)> {
            self.to_gregorian()
                .map(|date| (date.year, date.month, date.day))
        }

        /// Format with the Persian month name, e.g. `۱۲ مرداد ۱۴۰۲`.
        #[pyo3(name = "format_persian")]
        pub fn py_format_persian(&self) -> String {
            self.format_persian()
        }

        /// Format numerically, e.g. `۱۴۰۲/۰۵/۱۲`.
        #[pyo3(name = "format_numeric")]
        pub fn py_format_numeric(&self) -> String {
            self.format_numeric()
        }

        fn __repr__(&self) -> String {
            format!("JalaliDate({}, {}, {})", self.year, self.month, self.day)
        }

        fn __getnewargs__(&self) -> (i32, u8, u8) {
            (self.year, self.month, self.day)
        }
    }

    // Results are plain data: the constructor takes the fields in order and
    // `__getnewargs__` hands them back, which is all that `pickle` and `copy` need.
    #[pymethods]
    impl ProcessedDoc {
        #[new]
        fn py_new(
            normalized_text: String,
            formal_text: String,
            sentences: Vec<String>,
            tokens: Vec<String>,
            lemmas: Vec<String>,
            ezafe_markers: Vec<bool>,
        ) -> Self {
            Self {
                normalized_text,
                formal_text,
                sentences,
                tokens,
                lemmas,
                ezafe_markers,
            }
        }

        #[allow(clippy::type_complexity)]
        fn __getnewargs__(
            &self,
        ) -> (
            String,
            String,
            Vec<String>,
            Vec<String>,
            Vec<String>,
            Vec<bool>,
        ) {
            let doc = self.clone();
            (
                doc.normalized_text,
                doc.formal_text,
                doc.sentences,
                doc.tokens,
                doc.lemmas,
                doc.ezafe_markers,
            )
        }
    }

    #[pymethods]
    impl Pipeline {
        /// Python constructor: pack paths are loaded only with the `models` feature.
        #[new]
        #[pyo3(signature = (unify_digits=true, strip_diacritics=true, fix_zwnj=true, pos_pack=None, ner_pack=None, ezafe_pack=None, depparse_pack=None))]
        #[allow(unused_variables)]
        #[allow(clippy::too_many_arguments)]
        pub fn py_new(
            py: Python<'_>,
            unify_digits: bool,
            strip_diacritics: bool,
            fix_zwnj: bool,
            pos_pack: Option<PathBuf>,
            ner_pack: Option<PathBuf>,
            ezafe_pack: Option<PathBuf>,
            depparse_pack: Option<PathBuf>,
        ) -> PyResult<Self> {
            py.allow_threads(|| {
                #[cfg(feature = "models")]
                let mut pipe = Self::create(unify_digits, strip_diacritics, fix_zwnj);
                #[cfg(not(feature = "models"))]
                let pipe = Self::create(unify_digits, strip_diacritics, fix_zwnj);

                #[cfg(feature = "models")]
                {
                    for (task, path) in [
                        ("pos", pos_pack),
                        ("ner", ner_pack),
                        ("ezafe", ezafe_pack),
                        ("depparse", depparse_pack),
                    ] {
                        if let Some(path) = path {
                            // Same rule as `ModelPack.__new__`: a missing directory
                            // is FileNotFoundError, not a generic ValueError.
                            if !path.is_dir() {
                                return Err(pyo3::exceptions::PyFileNotFoundError::new_err(
                                    format!(
                                        "no such model pack directory for {task}: {}",
                                        path.display()
                                    ),
                                ));
                            }
                            pipe.load_pack(task, path)
                                .map_err(pyo3::exceptions::PyValueError::new_err)?;
                        }
                    }
                }
                #[cfg(not(feature = "models"))]
                {
                    if pos_pack.is_some()
                        || ner_pack.is_some()
                        || ezafe_pack.is_some()
                        || depparse_pack.is_some()
                    {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "model packs require the `models` feature",
                        ));
                    }
                }
                Ok(pipe)
            })
        }

        /// The constructor arguments, so a worker process rebuilds the pipeline and
        /// loads its packs from the same paths.
        #[allow(clippy::type_complexity)]
        fn __getnewargs__(
            &self,
        ) -> (
            bool,
            bool,
            bool,
            Option<PathBuf>,
            Option<PathBuf>,
            Option<PathBuf>,
            Option<PathBuf>,
        ) {
            let config = &self.normalizer.config;
            #[cfg(feature = "models")]
            let [pos, ner, ezafe, depparse] = [&self.pos, &self.ner, &self.ezafe, &self.depparse]
                .map(|pack| pack.as_ref().map(|pack| pack.path.clone()));
            #[cfg(not(feature = "models"))]
            let [pos, ner, ezafe, depparse] = [None, None, None, None];
            (
                config.unify_digits,
                config.strip_diacritics,
                config.fix_zwnj,
                pos,
                ner,
                ezafe,
                depparse,
            )
        }

        /// Python `pos`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "pos")]
        pub fn py_pos(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::TaggedToken>> {
            py.allow_threads(|| self.pos(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `ner`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "ner")]
        pub fn py_ner(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::Entity>> {
            py.allow_threads(|| self.ner(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `ezafe`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "ezafe")]
        pub fn py_ezafe(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::TaggedToken>> {
            py.allow_threads(|| self.ezafe(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `pos_batch`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "pos_batch")]
        pub fn py_pos_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::TaggedToken>>> {
            py.allow_threads(|| self.pos_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `ner_batch`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "ner_batch")]
        pub fn py_ner_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::Entity>>> {
            py.allow_threads(|| self.ner_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `ezafe_batch`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "ezafe_batch")]
        pub fn py_ezafe_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::TaggedToken>>> {
            py.allow_threads(|| self.ezafe_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `depparse`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "depparse")]
        pub fn py_depparse(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::Dependency>> {
            py.allow_threads(|| self.depparse(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `depparse_batch`: releases the GIL and maps errors to `ValueError`.
        #[cfg(feature = "models")]
        #[pyo3(name = "depparse_batch")]
        pub fn py_depparse_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::Dependency>>> {
            py.allow_threads(|| self.depparse_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `__call__`: runs [`Pipeline::process`] with the GIL released.
        pub fn __call__(&self, py: Python<'_>, text: &str) -> ProcessedDoc {
            py.allow_threads(|| self.process(text))
        }

        /// Python `process_batch`; the GIL is released.
        #[pyo3(name = "process_batch")]
        pub fn py_process_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<ProcessedDoc> {
            py.allow_threads(|| self.process_batch(&texts))
        }

        /// Python `process`: optional `stages` select the stages and unknown names raise
        /// `ValueError`.
        #[pyo3(name = "process", signature = (text, stages=None))]
        pub fn py_process(
            &self,
            py: Python<'_>,
            text: &str,
            stages: Option<Vec<String>>,
        ) -> PyResult<ProcessedDoc> {
            match stages {
                Some(stages) => {
                    let opts = ProcessOptions::from_stages_checked(&stages)
                        .map_err(pyo3::exceptions::PyValueError::new_err)?;
                    Ok(py.allow_threads(|| self.process_with(text, &opts)))
                }
                None => Ok(py.allow_threads(|| self.process(text))),
            }
        }

        /// Python `mask`: maps errors to `ValueError`.
        #[pyo3(name = "mask", signature = (text, maskers, mask_token=None))]
        pub fn py_mask(
            &self,
            py: Python<'_>,
            text: &str,
            maskers: Vec<String>,
            mask_token: Option<String>,
        ) -> PyResult<String> {
            py.allow_threads(|| self.mask(text, &maskers, mask_token.as_deref()))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `sent_tokenize`: one string per sentence.
        pub fn sent_tokenize(&self, py: Python<'_>, text: &str) -> Vec<String> {
            py.allow_threads(|| {
                SentenceSplitter::split(text)
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            })
        }

        /// Python `normalize`: applies `stages` in order when given, else the full normalizer.
        #[pyo3(signature = (text, stages=None))]
        pub fn normalize(
            &self,
            py: Python<'_>,
            text: &str,
            stages: Option<Vec<String>>,
        ) -> PyResult<String> {
            py.allow_threads(|| match stages {
                Some(stages) => self
                    .normalize_with(text, &stages)
                    .map_err(pyo3::exceptions::PyValueError::new_err),
                None => Ok(self.normalizer.normalize(text).into_owned()),
            })
        }

        /// Python `tokenize`: surface tokens with the word-tokenizer switches.
        #[pyo3(name = "tokenize")]
        #[pyo3(
            signature = (
                text,
                join_verb_parts=false,
                join_abbreviations=false,
                separate_emoji=false,
                replace_links=false,
                replace_ids=false,
                replace_emails=false,
                replace_numbers=false,
                replace_hashtags=false
            )
        )]
        #[allow(clippy::too_many_arguments)]
        pub fn py_tokenize(
            &self,
            py: Python<'_>,
            text: &str,
            join_verb_parts: bool,
            join_abbreviations: bool,
            separate_emoji: bool,
            replace_links: bool,
            replace_ids: bool,
            replace_emails: bool,
            replace_numbers: bool,
            replace_hashtags: bool,
        ) -> Vec<String> {
            let options = word_tokenizer::WordTokenizerOptions {
                join_verb_parts,
                join_abbreviations,
                separate_emoji,
                replace_links,
                replace_ids,
                replace_emails,
                replace_numbers,
                replace_hashtags,
            };
            py.allow_threads(|| Pipeline::tokenize(self, text, &options))
        }

        /// Python `tokenize_spans`: tokens with character offsets.
        #[pyo3(name = "tokenize_spans")]
        pub fn py_tokenize_spans(&self, py: Python<'_>, text: &str) -> Vec<(String, usize, usize)> {
            py.allow_threads(|| self.tokenize_char_spans(text))
        }

        /// Python `number_to_words`: accepts an int or digit string and raises
        /// `TypeError` otherwise.
        #[pyo3(name = "number_to_words")]
        pub fn py_number_to_words(
            &self,
            value: &pyo3::Bound<'_, pyo3::types::PyAny>,
        ) -> PyResult<String> {
            if let Ok(number) = value.extract::<i64>() {
                return Ok(utilities::number_to_words(number));
            }
            if value.is_instance_of::<pyo3::types::PyInt>() {
                return Err(pyo3::exceptions::PyOverflowError::new_err(
                    "number out of range for i64",
                ));
            }
            if let Ok(text) = value.extract::<String>() {
                return utilities::number_to_words_text(&text)
                    .map_err(pyo3::exceptions::PyValueError::new_err);
            }
            Err(pyo3::exceptions::PyTypeError::new_err(
                "expected int or str",
            ))
        }

        /// Python `ngrams`: maps range errors to `ValueError`.
        #[pyo3(name = "ngrams", signature = (text, min_n=1, max_n=1))]
        pub fn py_ngrams(
            &self,
            py: Python<'_>,
            text: &str,
            min_n: i128,
            max_n: i128,
        ) -> PyResult<Vec<String>> {
            let (min_n, max_n) = (count(min_n, "min_n")?, count(max_n, "max_n")?);
            py.allow_threads(|| self.ngrams(text, min_n, max_n))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `rake`: top `n` keywords, normalized first.
        #[pyo3(name = "rake", signature = (text, n=5, max_length=3))]
        pub fn py_rake(
            &self,
            py: Python<'_>,
            text: &str,
            n: i128,
            max_length: i128,
        ) -> PyResult<Vec<String>> {
            let (n, max_length) = (count(n, "n")?, count(max_length, "max_length")?);
            Ok(py.allow_threads(|| self.rake(text, n, max_length)))
        }

        /// Python `textrank`: top `n` keywords, normalized first.
        #[pyo3(name = "textrank", signature = (text, n=5, max_length=3, window=2))]
        pub fn py_textrank(
            &self,
            py: Python<'_>,
            text: &str,
            n: i128,
            max_length: i128,
            window: i128,
        ) -> PyResult<Vec<String>> {
            let (n, max_length) = (count(n, "n")?, count(max_length, "max_length")?);
            let window = count(window, "window")?;
            Ok(py.allow_threads(|| self.textrank(text, n, max_length, window)))
        }

        /// Python `keyboard_noise`: default options with the optional `seed`.
        #[pyo3(name = "keyboard_noise", signature = (text, seed=None))]
        pub fn py_keyboard_noise(
            &self,
            py: Python<'_>,
            text: &str,
            seed: Option<i128>,
        ) -> PyResult<String> {
            let seed = seed
                .map(|s| {
                    u64::try_from(s).map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "seed must be in 0..={}, got {s}",
                            u64::MAX
                        ))
                    })
                })
                .transpose()?;
            let options = augment::KeyboardNoiseOptions {
                seed,
                ..Default::default()
            };
            Ok(py.allow_threads(|| augment::keyboard_noise(text, options)))
        }

        /// Python `ocr_noise`: default options with the optional `seed`.
        #[pyo3(name = "ocr_noise", signature = (text, seed=None))]
        pub fn py_ocr_noise(
            &self,
            py: Python<'_>,
            text: &str,
            seed: Option<i128>,
        ) -> PyResult<String> {
            let seed = seed
                .map(|s| {
                    u64::try_from(s).map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "seed must be in 0..={}, got {s}",
                            u64::MAX
                        ))
                    })
                })
                .transpose()?;
            let options = augment::OcrNoiseOptions {
                seed,
                ..Default::default()
            };
            Ok(py.allow_threads(|| augment::ocr_noise(text, options)))
        }

        /// Python `whitespace_noise`: default options with the optional `seed`.
        #[pyo3(name = "whitespace_noise", signature = (text, seed=None))]
        pub fn py_whitespace_noise(
            &self,
            py: Python<'_>,
            text: &str,
            seed: Option<i128>,
        ) -> PyResult<String> {
            let seed = seed
                .map(|s| {
                    u64::try_from(s).map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(format!(
                            "seed must be in 0..={}, got {s}",
                            u64::MAX
                        ))
                    })
                })
                .transpose()?;
            let options = augment::WhitespaceNoiseOptions {
                seed,
                ..Default::default()
            };
            Ok(py.allow_threads(|| augment::whitespace_noise(text, options)))
        }

        /// Python `to_tajik`: Persian letters to Tajik Cyrillic.
        #[pyo3(name = "to_tajik")]
        pub fn py_to_tajik(&self, py: Python<'_>, text: &str) -> String {
            py.allow_threads(|| transliterate::to_tajik(text))
        }

        /// Python `to_persian`: Tajik Cyrillic to Persian letters.
        #[pyo3(name = "to_persian")]
        pub fn py_to_persian(&self, py: Python<'_>, text: &str) -> String {
            py.allow_threads(|| transliterate::to_persian(text))
        }

        /// Python `persianize`: replaces known loanwords with Persian equivalents.
        #[pyo3(name = "persianize")]
        pub fn py_persianize(&self, py: Python<'_>, text: &str) -> String {
            py.allow_threads(|| utilities::persianize(text))
        }

        /// Python `persianize_suggest`: loanword matches as `(word, alternatives, start, end)`.
        #[pyo3(name = "persianize_suggest")]
        pub fn py_persianize_suggest(
            &self,
            py: Python<'_>,
            text: &str,
        ) -> Vec<(String, Vec<String>, usize, usize)> {
            py.allow_threads(|| {
                utilities::persianize_suggest(text)
                    .into_iter()
                    .map(|item| (item.word, item.alternatives, item.start, item.end))
                    .collect()
            })
        }

        /// Python `lemmatize`: lemma of one word.
        pub fn lemmatize(&self, word: &str) -> String {
            self.morphology.lemmatize(word).into_owned()
        }

        /// Python `lemmatize_verb`: lemma plus present stem when the word is a verb.
        #[pyo3(name = "lemmatize_verb")]
        pub fn py_lemmatize_verb(&self, word: &str) -> (String, Option<String>) {
            self.lemmatize_verb(word)
        }

        /// Python `stem`: stems one word.
        #[pyo3(name = "stem")]
        pub fn py_stem(&self, word: &str) -> String {
            self.stem(word)
        }

        /// Python `conjugate`: forms as a map, or `None` for an unknown verb.
        #[pyo3(name = "conjugate")]
        pub fn py_conjugate<'py>(
            &self,
            py: Python<'py>,
            verb: &str,
        ) -> Option<Bound<'py, pyo3::types::PyDict>> {
            // A `HashMap` iterates in a different order per process and per call,
            // so `list(result)` changed between two calls in one session. The dict
            // is built in field order, which keeps the result stable.
            let conjugation = self.conjugate(verb)?;
            use pyo3::types::PyDictMethods;
            let dict = pyo3::types::PyDict::new_bound(py);
            for (field, forms) in conjugation.into_pairs() {
                dict.set_item(field, forms).ok()?;
            }
            Some(dict)
        }

        /// Python `split_token`: morphemes of one fused token.
        #[pyo3(name = "split_token")]
        pub fn py_split_token(&self, token: &str) -> Vec<String> {
            self.split_token(token)
        }

        /// Python `spell_suggest`: up to `n` candidates.
        #[pyo3(name = "spell_suggest", signature = (word, n=5))]
        pub fn py_spell_suggest(&self, word: &str, n: i128) -> PyResult<Vec<String>> {
            Ok(self.spell_suggest(word, count(n, "n")?))
        }

        /// Python `spell_correct`: normalizes then corrects the text.
        #[pyo3(name = "spell_correct")]
        pub fn py_spell_correct(&self, py: Python<'_>, text: &str) -> String {
            py.allow_threads(|| self.spell_correct(text))
        }

        /// Python `comparative`: comparative form of an adjective.
        #[pyo3(name = "comparative")]
        pub fn py_comparative(&self, adj: &str) -> String {
            self.comparative(adj)
        }

        /// Python `superlative`: superlative form of an adjective.
        #[pyo3(name = "superlative")]
        pub fn py_superlative(&self, adj: &str) -> String {
            self.superlative(adj)
        }

        /// Python `plural`: plural form of a noun.
        #[pyo3(name = "plural")]
        pub fn py_plural(&self, noun: &str) -> String {
            self.plural(noun)
        }

        /// Python `possessive`: possessive form for person `0..=5`, or `None`.
        #[pyo3(name = "possessive")]
        pub fn py_possessive(&self, noun: &str, person: i128) -> Option<String> {
            self.possessive(noun, usize::try_from(person).ok()?)
        }

        /// Python `is_stopword`: whether the word is in the bundled list.
        pub fn is_stopword(&self, word: &str) -> bool {
            stopwords::is_stopword(word)
        }

        /// Python `remove_stopwords`: drops stopword tokens, keeping the rest in order.
        pub fn remove_stopwords(&self, tokens: Vec<String>) -> Vec<String> {
            stopwords::remove_stopwords(tokens)
        }

        /// Python `stopwords`: every bundled stopword.
        pub fn stopwords(&self) -> Vec<String> {
            stopwords::stopwords()
        }
    }

    #[pymethods]
    impl embeddings::Embeddings {
        /// Python constructor: loads vectors from `path`.
        #[new]
        pub fn py_new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
            // `docs/API_CONVENTIONS.md` promises FileNotFoundError for a missing
            // file; a bare IOError is not one, so `except FileNotFoundError`
            // missed it. Every other load error stays an OSError.
            if !path.exists() {
                return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                    "no such embedding file: {}",
                    path.display()
                )));
            }
            py.allow_threads(|| Self::load(path))
                .map_err(pyo3::exceptions::PyIOError::new_err)
        }

        fn __len__(&self) -> usize {
            self.len()
        }

        fn __getnewargs__(&self) -> (PathBuf,) {
            (self.path.clone(),)
        }

        #[getter(dim)]
        fn py_dim(&self) -> usize {
            self.dim()
        }

        /// Storage width of the file the vectors were loaded from: "f32" or "f16".
        #[getter(dtype)]
        fn py_dtype(&self) -> &'static str {
            self.dtype().as_str()
        }

        /// Python `contains`: vocabulary membership.
        #[pyo3(name = "contains")]
        pub fn py_contains(&self, word: &str) -> bool {
            self.contains(word)
        }

        /// Python `vector`: a copy of the row, or `None` for an unknown word.
        #[pyo3(name = "vector")]
        pub fn py_vector(&self, word: &str) -> Option<Vec<f32>> {
            self.vector(word).map(<[f32]>::to_vec)
        }

        /// Python `similarity`: cosine similarity, or `None` when either word is unknown.
        #[pyo3(name = "similarity")]
        pub fn py_similarity(&self, first: &str, second: &str) -> Option<f32> {
            self.similarity(first, second)
        }

        /// Python `sentence_vector`: mean vector of the known words.
        #[pyo3(name = "sentence_vector")]
        pub fn py_sentence_vector(&self, py: Python<'_>, text: &str) -> Vec<f32> {
            py.allow_threads(|| self.sentence_vector(text))
        }

        /// Python `sentence_vectors`: releases the GIL while averaging each text.
        #[pyo3(name = "sentence_vectors")]
        pub fn py_sentence_vectors(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<f32>> {
            py.allow_threads(|| self.sentence_vectors(&texts))
        }

        /// Python `sentence_similarity`: cosine similarity of the two sentence vectors.
        #[pyo3(name = "sentence_similarity")]
        pub fn py_sentence_similarity(&self, py: Python<'_>, first: &str, second: &str) -> f32 {
            py.allow_threads(|| self.sentence_similarity(first, second))
        }

        /// Python `alignment_similarity`: word-to-word best-match similarity.
        #[pyo3(name = "alignment_similarity")]
        #[pyo3(signature = (first, second))]
        pub fn py_alignment_similarity(&self, py: Python<'_>, first: &str, second: &str) -> f32 {
            py.allow_threads(|| self.alignment_similarity(first, second))
        }

        /// Python `most_similar`: up to `n` neighbours by descending cosine similarity.
        #[pyo3(name = "most_similar", signature = (word, n=5))]
        pub fn py_most_similar(
            &self,
            py: Python<'_>,
            word: &str,
            n: i128,
        ) -> PyResult<Vec<(String, f32)>> {
            let n = count(n, "n")?;
            Ok(py.allow_threads(|| self.most_similar(word, n)))
        }
    }

    /// Result spans expose ``label`` regardless of the task, so user code can
    /// loop over POS, NER and dependency output the same way
    /// (`docs/API_CONVENTIONS.md` rule 4).
    #[cfg(feature = "models")]
    #[pymethods]
    impl models::TaggedToken {
        #[new]
        fn py_new(text: String, tag: String, start: usize, end: usize) -> Self {
            Self {
                text,
                tag,
                start,
                end,
            }
        }

        fn __getnewargs__(&self) -> (&str, &str, usize, usize) {
            (&self.text, &self.tag, self.start, self.end)
        }

        #[getter(label)]
        fn py_label(&self) -> &str {
            &self.tag
        }
    }

    #[cfg(feature = "models")]
    #[pymethods]
    impl models::Entity {
        #[new]
        fn py_new(text: String, label: String, start: usize, end: usize) -> Self {
            Self {
                text,
                label,
                start,
                end,
            }
        }

        fn __getnewargs__(&self) -> (&str, &str, usize, usize) {
            (&self.text, &self.label, self.start, self.end)
        }
    }

    #[cfg(feature = "models")]
    #[pymethods]
    impl models::Dependency {
        #[new]
        #[pyo3(signature = (text, head, relation, start, end))]
        fn py_new(
            text: String,
            head: Option<usize>,
            relation: String,
            start: usize,
            end: usize,
        ) -> Self {
            Self {
                text,
                head,
                relation,
                start,
                end,
            }
        }

        fn __getnewargs__(&self) -> (&str, Option<usize>, &str, usize, usize) {
            (&self.text, self.head, &self.relation, self.start, self.end)
        }

        #[getter(label)]
        fn py_label(&self) -> &str {
            &self.relation
        }
    }

    #[cfg(feature = "models")]
    #[pymethods]
    impl models::ModelPack {
        /// Python constructor: loads a pack directory.
        ///
        /// `task` selects a head from a merged pack. It is optional so every
        /// existing single-task pack keeps working with `ModelPack(path)`.
        #[new]
        #[pyo3(signature = (path, task=None))]
        pub fn py_new(py: Python<'_>, path: PathBuf, task: Option<&str>) -> PyResult<Self> {
            // `docs/API_CONVENTIONS.md` promises FileNotFoundError for a missing
            // pack, so a missing directory is not a ValueError like any other
            // bad pack.
            if !path.is_dir() {
                return Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                    "no such model pack directory: {}",
                    path.display()
                )));
            }
            py.allow_threads(|| Self::load_task(path, task))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        fn __getnewargs__(&self) -> (PathBuf, &str) {
            (self.path.clone(), self.task())
        }

        /// Python `tags_from_words`: tags for pre-tokenized words.
        #[pyo3(name = "tags_from_words")]
        pub fn py_tags_from_words(
            &self,
            py: Python<'_>,
            words: Vec<String>,
        ) -> PyResult<Vec<(String, String)>> {
            let words: Vec<&str> = words.iter().map(String::as_str).collect();
            py.allow_threads(|| self.tags_from_words(&words))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `tags`: tagged tokens for `text`, with the GIL released.
        #[pyo3(name = "tags")]
        pub fn py_tags(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::TaggedToken>> {
            py.allow_threads(|| self.tags(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `entities`: entities for `text`, with the GIL released.
        #[pyo3(name = "entities")]
        pub fn py_entities(&self, py: Python<'_>, text: &str) -> PyResult<Vec<models::Entity>> {
            py.allow_threads(|| self.entities(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `tags_batch`: tagged tokens per text, with the GIL released.
        #[pyo3(name = "tags_batch")]
        pub fn py_tags_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::TaggedToken>>> {
            py.allow_threads(|| self.tags_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `entities_batch`: entities per text, with the GIL released.
        #[pyo3(name = "entities_batch")]
        pub fn py_entities_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<models::Entity>>> {
            py.allow_threads(|| self.entities_batch(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `sentence_vector`: L2-normalised mean-pooled vector.
        #[pyo3(name = "sentence_vector")]
        pub fn py_sentence_vector(&self, py: Python<'_>, text: &str) -> PyResult<Vec<f32>> {
            py.allow_threads(|| self.sentence_vector(text))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `sentence_vectors`: batch form of `sentence_vector`.
        #[pyo3(name = "sentence_vectors")]
        pub fn py_sentence_vectors(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
        ) -> PyResult<Vec<Vec<f32>>> {
            py.allow_threads(|| self.sentence_vectors(&texts))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `score_pairs`: cross-encoder relevance logit for a pair.
        #[pyo3(name = "score_pairs")]
        pub fn py_score_pairs(&self, py: Python<'_>, query: &str, passage: &str) -> PyResult<f32> {
            py.allow_threads(|| self.score_pairs(query, passage))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `score_pairs_batch`: batch form of `score_pairs`.
        #[pyo3(name = "score_pairs_batch")]
        pub fn py_score_pairs_batch(
            &self,
            py: Python<'_>,
            pairs: Vec<(String, String)>,
        ) -> PyResult<Vec<f32>> {
            py.allow_threads(|| self.score_pairs_batch(&pairs))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        /// Python `labels`: label names as owned strings.
        #[pyo3(name = "labels")]
        pub fn py_labels(&self) -> Vec<String> {
            self.labels().to_vec()
        }

        /// Python `task`: the pack task.
        #[getter(task)]
        pub fn py_task(&self) -> &str {
            self.task()
        }

        /// Python `max_len`: maximum token count the pack accepts.
        #[getter(max_len)]
        pub fn py_max_len(&self) -> usize {
            self.max_len()
        }
    }

    #[pymodule]
    pub fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        // From the crate manifest, so it cannot drift from Cargo.toml.
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("DEFAULT_MASKERS", crate::maskers::DEFAULT_MASKERS.to_vec())?;
        m.add_class::<Pipeline>()?;
        m.add_class::<ProcessedDoc>()?;
        m.add_class::<dates::Jalali>()?;
        m.add_class::<embeddings::Embeddings>()?;
        #[cfg(feature = "models")]
        m.add_class::<models::ModelPack>()?;
        #[cfg(feature = "models")]
        m.add_class::<models::TaggedToken>()?;
        #[cfg(feature = "models")]
        m.add_class::<models::Entity>()?;
        #[cfg(feature = "models")]
        m.add_class::<models::Dependency>()?;
        #[cfg(feature = "hub")]
        {
            use crate::hub::py::*;
            m.add_function(wrap_pyfunction!(_hub_registry, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_cache_dir, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_pull, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_cached, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_info, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_remove, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_unlock, m)?)?;
            m.add_function(wrap_pyfunction!(_hub_verify, m)?)?;
            m.add_function(wrap_pyfunction!(_run_cli, m)?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_end_to_end_pipeline() {
        let nlp = Pipeline::create(true, true, true);
        let doc = nlp
            .process("من در سال 2026 به کتاب   ها نگاه مي كنم چون سرعتش بالاست! نظر د. احمدي چيه؟");
        assert_eq!(
            doc.formal_text,
            "من در سال ۲۰۲۶ به کتاب\u{200C}ها نگاه می\u{200C}کنم چون سرعتش بالا است! نظر د. احمدی چیست؟"
        );
        assert_eq!(doc.sentences.len(), 2);
    }

    #[test]
    fn test_tokenizer_and_lemma_fixes() {
        let nlp = Pipeline::create(true, true, true);

        fn tokens(text: &str) -> Vec<&str> {
            Tokenizer::tokenize(text)
                .into_iter()
                .map(|t| t.text)
                .collect()
        }
        assert_eq!(tokens("در سال 2026."), ["در", "سال", "2026", "."]);
        assert_eq!(tokens("نظر dsm4 و A1C"), ["نظر", "dsm4", "و", "A1C"]);

        let lemma = |word: &str| nlp.morphology.lemmatize(word).into_owned();
        assert_eq!(lemma("کرده"), "کرد");
        assert_eq!(lemma("بودند"), "بود");
        assert_eq!(lemma("نوشت"), "نوشت");
        assert_eq!(lemma("ش"), "او");
        assert_eq!(lemma("همهٔ"), "همه");
        assert_eq!(lemma("اخیراً"), "اخیراً");
        assert_eq!(lemma("20"), "20");
        // Broken plurals map to their singular; a lexicon cleanup once turned
        // these rows into identities.
        assert_eq!(lemma("کتب"), "کتاب");
        assert_eq!(lemma("قوانین"), "قانون");
    }

    #[test]
    fn test_stemming() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.stem("کتاب‌ها"), "کتاب");
        assert_eq!(nlp.stem("خانه‌هایی"), "خانه");
        assert_eq!(nlp.stem("می‌روم"), "رفت");
        assert_eq!(nlp.stem("تنها"), "تنها");
        // Spaceless plurals reduce to the singular, not their own lemmas.
        assert_eq!(nlp.stem("کتابها"), "کتاب");
        assert_eq!(nlp.morphology.lemmatize("کتابهای"), "کتاب");
        assert_eq!(nlp.morphology.lemmatize("بعدها"), "بعدها");
    }

    #[test]
    fn verb_forms_do_not_stem_to_a_prefix_plus_a_clitic() {
        // The attached-suffix loop must not run on verbs: it would turn `کردیم` into
        // the noun `کردی` + `م`, and `رفت` into `رف` + `ت`, although `رف` is not
        // a word. A word that lemmatizes to a known verb keeps its verb lemma.
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.stem("کردیم"), "کرد");
        assert_eq!(nlp.stem("خوردیم"), "خورد");
        assert_eq!(nlp.stem("رفت"), "رفت");
        // The `گان` plural restores the `ه` of the singular, as `lemmatize` does.
        assert_eq!(nlp.stem("مردگان"), "مرده");
        assert_eq!(nlp.stem("مرد"), "مرد");
        // Nouns still stem through their suffix.
        assert_eq!(nlp.stem("کتاب‌ها"), "کتاب");
        assert_eq!(nlp.stem("خانه‌هایی"), "خانه");
    }

    #[test]
    fn a_verb_form_is_not_split_into_a_prefix_and_a_clitic() {
        // `split_token` stripped suffixes off verb forms: `رفت` split into a
        // bare past stem `رف` plus `ت`, and `بروم` into `بر` + `وم`.
        let nlp = Pipeline::create(true, true, true);
        for word in ["رفت", "بروم", "دارم", "کردیم"] {
            assert_eq!(nlp.split_token(word), [word], "{word:?} must stay whole");
        }
        // The documented splits survive.
        assert_eq!(nlp.split_token("کتابم"), ["کتاب", "م"]);
        assert_eq!(nlp.split_token("می‌روم"), ["می", "روم"]);
        assert_eq!(nlp.split_token("کتاب‌ها"), ["کتاب", "ها"]);
    }

    #[test]
    fn a_preverb_does_not_cut_a_verb_a_suffix_or_a_superlative() {
        // The verb guard must run before the preverb reading, or the preverb takes
        // the whole token and cuts known verb forms. A known noun plus a
        // plural suffix has a real morpheme boundary and must beat the preverb
        // guess too, and `ترین` must be in the suffix table so `بزرگترین`
        // does not split as `بزرگتر` + `ین`.
        let nlp = Pipeline::create(true, true, true);
        for word in ["بردم", "بازگشتم", "فروختم"] {
            assert_eq!(nlp.split_token(word), [word], "{word:?} must stay whole");
        }
        assert_eq!(nlp.split_token("درخواست‌ها"), ["درخواست", "ها"]);
        assert_eq!(nlp.split_token("درصدها"), ["درصد", "ها"]);
        assert_eq!(nlp.split_token("بزرگترین"), ["بزرگ", "ترین"]);
        assert_eq!(nlp.split_token("نزدیکترین"), ["نزدیک", "ترین"]);
        // The `می`/`نمی` reading is exempt from the guard: it binds a verb root.
        assert_eq!(nlp.split_token("نمی‌روم"), ["نمی", "روم"]);
    }

    #[test]
    fn a_word_that_is_also_a_clitic_form_keeps_its_word_reading() {
        // `بهت` is "shock" and `ازمون` is "exam", both in the shipped lexicons, but
        // the clitic table rewrote them: "I was stunned" became "to you hit I
        // became" and "I have a math exam" became "from us math I have".
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.process("بهت زده شدم").tokens, ["بهت", "زده", "شدم"]);
        assert_eq!(nlp.process("ازمون ریاضی دارم").tokens[0], "آزمون");
        // The genuine clitics still expand.
        assert_eq!(nlp.process("ازت ممنونم").tokens, ["از", "تو", "ممنونم"]);
        assert_eq!(nlp.process("بهش گفتم").tokens, ["به", "او", "گفتم"]);
    }

    #[test]
    fn the_copula_lemmatizes_like_its_other_persons() {
        // Every person of `هست`/`نیست` shares one lemma, `هست`, as in UD and
        // Hazm; `است` is its own. Some persons once reduced to `بود` and others
        // stayed bare.
        let nlp = Pipeline::create(true, true, true);
        for word in ["نیست", "هست", "هستم", "هستید", "هستند", "نیستند", "نیستی"]
        {
            assert_eq!(nlp.morphology.lemmatize(word), "هست", "{word:?}");
        }
        assert_eq!(nlp.morphology.lemmatize("است"), "است");
        // The contracted copula is `است`, not a noun (`ست` is in the noun table).
        assert_eq!(nlp.morphology.lemmatize("ست"), "است");
        // `هستی` is the noun "existence": neither treebank labels it `بود`.
        assert_eq!(nlp.morphology.lemmatize("هستی"), "هستی");
        // Not a copula: `هسته` + `‌ای` is the noun "nuclear".
        assert_eq!(nlp.morphology.lemmatize("هسته\u{200C}ای"), "هسته");
    }

    #[test]
    fn the_personless_modal_is_the_infinitive_lemma() {
        // UD labels `می‌توان` / `نمی‌توان` / `بتوان` as `توان` (36, 8 and 1 of
        // 1 occurrences), and every inflected person as `توانست` (14 + 4 + 3).
        // Both readings are in the verb table, so the personless form has to be
        // named explicitly.
        let nlp = Pipeline::create(true, true, true);
        for word in ["می\u{200C}توان", "نمی\u{200C}توان", "بتوان"] {
            assert_eq!(nlp.morphology.lemmatize(word), "توان", "{word:?}");
        }
        for word in ["می\u{200C}تواند", "می\u{200C}توانند", "می\u{200C}توانست"]
        {
            assert_eq!(nlp.morphology.lemmatize(word), "توانست", "{word:?}");
        }
    }

    #[test]
    fn a_homograph_takes_the_more_common_verb() {
        let nlp = Pipeline::create(true, true, true);
        for (word, lemma) in [
            ("می\u{200C}کند", "کرد"),
            ("نکند", "کرد"),
            ("بکند", "کرد"),
            ("ببرید", "برد"),
            ("می\u{200C}مانید", "ماند"),
            ("باشید", "بود"),
            ("نشوی", "شد"),
            // The whole stem still wins where it is the common verb.
            ("خوابید", "خوابید"),
            ("کشید", "کشید"),
            ("ترساند", "ترساند"),
            // A perfect ending needs a past stem, not a present one.
            ("رسانه\u{200C}ای", "رسانه"),
            ("اندیشه\u{200C}ای", "اندیشه"),
            ("رفته\u{200C}اند", "رفت"),
        ] {
            assert_eq!(nlp.morphology.lemmatize(word), lemma, "{word:?}");
        }
    }

    #[test]
    fn perfect_first_and_second_person_reduce_to_the_verb() {
        // Without the verb reading running first, these match a possessive clitic
        // and 1sg/2sg reduce to the participle instead of the stem.
        let nlp = Pipeline::create(true, true, true);
        let lemma = |word: &str| nlp.morphology.lemmatize(word).into_owned();
        assert_eq!(lemma("رفته‌ام"), "رفت");
        assert_eq!(lemma("رفته‌اند"), "رفت");
        assert_eq!(lemma("کرده‌ام"), "کرد");
        // A participle used as a noun still lemmatizes to its verb.
        assert_eq!(lemma("رفته"), "رفت");
    }

    #[test]
    fn a_noun_ending_in_he_does_not_join_the_copula() {
        // `خنده است` is a noun and the copula, not the perfect of `خندیدن`.
        let nlp = Pipeline::create(true, true, true);
        let options = word_tokenizer::WordTokenizerOptions {
            join_verb_parts: true,
            ..Default::default()
        };
        assert_eq!(nlp.tokenize("خنده است", &options), ["خنده", "است"]);
        assert_eq!(nlp.tokenize("کتاب است", &options), ["کتاب", "است"]);
        // A genuine participle chain still joins.
        assert_eq!(nlp.tokenize("رفته است", &options), ["رفته_است"]);
    }

    #[test]
    fn test_conjugation() {
        let nlp = Pipeline::create(true, true, true);
        let forms = nlp.conjugate("رفت").expect("رفت is a known verb");
        assert!(forms.past.contains(&"رفتم".to_string()));
        assert!(forms.present.contains(&"می‌روم".to_string()));
        assert!(forms.subjunctive.contains(&"بروم".to_string()));
        assert!(forms.future.contains(&"خواهم رفت".to_string()));
        assert!(forms.perfect.contains(&"رفته‌ام".to_string()));

        let bood = nlp.conjugate("بود").expect("بود is a known verb");
        assert!(bood.subjunctive.contains(&"باشم".to_string()));

        // The past stem comes straight from the verb table, so a row whose lemma
        // was the infinitive built `تبیدنم` instead of `تبیدم`.
        for (stem, past, lemma) in [("تب", "تبیدم", "تبید"), ("نیاز", "نیازیدم", "نیازید")]
        {
            let forms = nlp.conjugate(stem).expect("{stem} is a known verb");
            assert!(
                forms.past.contains(&past.to_string()),
                "{stem} -> {:?}",
                forms.past
            );
            assert_eq!(nlp.lemmatize_verb(&format!("می\u{200C}{stem}م")).0, lemma);
        }
    }

    #[test]
    fn a_preverb_verb_conjugates_preverb_first_and_reads_itself_back() {
        let nlp = Pipeline::create(true, true, true);
        let forms = nlp.conjugate("برگشت").expect("برگشت is a known verb");
        // The preverb leads and the imperfective marker attaches to the stem:
        // `برمی‌گردم`, not `می‌برگردم`. The normalizer folds `بر می‌گردم` to the
        // same string, so the two features agree about one word.
        for form in [
            "برمی\u{200C}گردم",
            "برنمی\u{200C}گردم",
            "برمی\u{200C}گشتم",
            "برنگشتم",
            "برگردم",
        ] {
            assert!(
                forms
                    .present
                    .iter()
                    .chain(&forms.negative_present)
                    .chain(&forms.imperfective_past)
                    .chain(&forms.negative_past)
                    .chain(&forms.subjunctive)
                    .any(|candidate| candidate == form),
                "{form:?} missing: present={:?}",
                forms.present
            );
            // And every emitted form is a word `conjugate` recognizes, so the
            // function is closed over its own output.
            assert!(
                nlp.conjugate(form).is_some(),
                "conjugate cannot read back {form:?}"
            );
        }
        // A verb without a preverb is unchanged.
        let plain = nlp.conjugate("رفت").expect("رفت is a known verb");
        assert!(plain.present.contains(&"می\u{200C}روم".to_string()));
    }

    #[test]
    fn a_non_word_is_not_given_a_verb_paradigm() {
        // `verbs.tsv` keyed the real present stems گذر/شنو/یاب to the lemmas گدشت/
        // شنفت/یابید, which are not Persian words: absent from all 187,582 nouns
        // and all 27,132 frequency entries. `conjugate` then built a full paradigm
        // for a spelling nobody writes. The present-stem rows stay (they carry
        // می‌گذرم / می‌شنوم / می‌یابم) and point at the real lemmas.
        let nlp = Pipeline::create(true, true, true);
        // `گدشت` and `شنفت` are misspellings of `گذشت` and `شنید`: neither appears
        // in all 187,582 nouns or all 27,132 frequency entries. `یابید` was also
        // listed as a fake lemma, but it is a real word (2pl present of `یافت`), so
        // only its bogus *lemma* row was removed — conjugating it is correct.
        for typo in ["گدشت", "شنفت"] {
            assert!(
                nlp.conjugate(typo).is_none(),
                "{typo:?} must not conjugate as a verb"
            );
        }
        assert_eq!(
            nlp.lemmatize_verb("یابید").0,
            "یافت",
            "یابید is a form of یافت, not a lemma of its own"
        );
        // The real verbs that look similar still work, both directions.
        for (form, lemma) in [
            ("می\u{200C}گذرم", "گذشت"),
            ("می\u{200C}شنوم", "شنید"),
            ("می\u{200C}یابم", "یافت"),
            ("گذشتم", "گذشت"),
            ("شنیدم", "شنید"),
            ("یافتم", "یافت"),
        ] {
            assert!(nlp.conjugate(form).is_some(), "conjugate lost {form:?}");
            let lemmas = nlp.process(form).lemmas;
            assert!(
                lemmas.iter().any(|found| found == lemma),
                "{form:?} -> {lemmas:?}, expected {lemma:?}"
            );
        }
    }

    #[test]
    fn a_vowel_initial_verbs_glided_paradigm_reads_itself_back() {
        // `آمد` starts with a vowel, so the ب/ن prefixes add a `ی` glide and drop
        // the madda (`نیامدم`, `بیایم`). The noun table is a surface-frequency list
        // that also holds those spellings, so the glide match is only accepted when
        // the token is really in the candidate verb's paradigm — otherwise `نیاز`
        // reads as `آزد` and `بیار` as `آرد`.
        let nlp = Pipeline::create(true, true, true);
        let forms = nlp.conjugate("آمد").expect("آمد is a known verb");
        let mut checked = 0;
        for group in [
            &forms.past,
            &forms.negative_past,
            &forms.imperfective_past,
            &forms.present,
            &forms.negative_present,
            &forms.subjunctive,
        ] {
            for form in group {
                checked += 1;
                assert!(
                    nlp.conjugate(form).is_some(),
                    "conjugate cannot read back {form:?}"
                );
                assert_eq!(
                    nlp.lemmatize_verb(form).0,
                    "آمد",
                    "{form:?} did not resolve to آمد"
                );
            }
        }
        assert!(checked >= 36, "only {checked} forms checked");
        // Real nouns that merely look like glide forms stay nouns.
        for noun in ["نیاز", "بیار", "بیابان", "بیدار", "بیاور"] {
            assert_eq!(
                nlp.lemmatize_verb(noun).0,
                noun,
                "{noun} was read as a verb"
            );
        }
    }

    #[test]
    fn spell_correct_keeps_line_breaks_and_negation() {
        // `detokenize` joins tokens with spaces, so correcting a whole paragraph
        // collapsed every line break into one space and turned a multi-line
        // document into a single run-on line.
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.spell_correct("سلام\nدنیا"), "سلام\nدنیا");
        assert_eq!(
            nlp.spell_correct("خط اول\nخط دوم\nخط سوم"),
            "خط اول\nخط دوم\nخط سوم"
        );
        assert_eq!(nlp.spell_correct("a\n\nb"), "a\n\nb");
        assert_eq!(nlp.spell_correct("سلام\r\nدنیا"), "سلام\r\nدنیا");
        // A lone `\r` that is not a line ending must not recurse forever. The
        // guard must test for `\n`, the split character; testing `\r` would make
        // `a\rb` call itself with the identical input until the stack overflows.
        // The normalizer turns it into a space, which is the documented rule.
        assert_eq!(nlp.spell_correct("a\rb"), "a b");
        assert_eq!(nlp.spell_correct("\rآ"), "آ");
        assert_eq!(nlp.spell_correct("آ\rب"), "آ ب");
        // A negated verb is a known form, not a misspelling to "fix".
        assert_eq!(nlp.spell_correct("او دیروز نیامد"), "او دیروز نیامد");
        assert_eq!(nlp.spell_correct("من نمی\u{200C}روم"), "من نمی\u{200C}روم");
    }

    #[test]
    fn test_inflection() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.comparative("خوب"), "بهتر");
        assert_eq!(nlp.comparative("بزرگ"), "بزرگ‌تر");
        assert_eq!(nlp.superlative("بزرگ"), "بزرگ‌ترین");
        assert_eq!(nlp.plural("کتاب"), "کتاب‌ها");
        assert_eq!(nlp.possessive("خانه", 0), Some("خانه‌ام".to_string()));
        assert_eq!(nlp.possessive("دنیا", 0), Some("دنیایم".to_string()));
        assert_eq!(nlp.possessive("پا", 3), Some("پایمان".to_string()));
        assert_eq!(nlp.possessive("بازو", 2), Some("بازویش".to_string()));
        assert_eq!(nlp.comparative(""), "");
        assert_eq!(nlp.superlative(""), "");
        assert_eq!(nlp.plural(""), "");
        assert_eq!(nlp.possessive("", 0), Some(String::new()));
        assert_eq!(nlp.possessive("", 6), None);
    }

    #[test]
    fn test_token_split() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.split_token("کتاب‌ها"), ["کتاب", "ها"]);
        assert_eq!(nlp.split_token("بهش"), ["به", "او"]);
        assert_eq!(nlp.split_token("می‌روم"), ["می", "روم"]);
        assert!(nlp.split_token("").is_empty());
    }

    #[test]
    fn ordinary_words_ending_in_copula_are_left_alone() {
        // These are words, not a stem plus `است`. The old rule appended a `ه` and
        // split them, and the lexicon's one-off entries made the result "valid".
        let nlp = Pipeline::create(true, true, true);
        for text in [
            "کتاب خوب است",
            "دست من",
            "هست",
            "نیست",
            "چیست",
            "درست",
            "مست",
        ] {
            assert_eq!(
                nlp.process(text).formal_text,
                text,
                "{text:?} must not be split"
            );
        }

        // A real copula still expands, and the stem is the base, not base + `ه`.
        assert_eq!(nlp.process("بالاست").formal_text, "بالا است");
        assert_eq!(nlp.process("کتاب\u{200C}ست").formal_text, "کتاب است");
        assert_eq!(nlp.process("کتابست").formal_text, "کتاب است");
        assert_eq!(nlp.process("عالیست").formal_text, "عالی است");
    }

    #[test]
    fn known_whole_words_are_not_split_on_a_prefix() {
        // `بر`+`نامه` and `در`+`خت` are both lexicon words, so the prefix loop used
        // to win before the whole-word check; these are ordinary words.
        let nlp = Pipeline::create(true, true, true);
        for word in ["برنامه", "درخت", "بازار", "واژه", "دریا", "فروشگاه"]
        {
            assert_eq!(nlp.split_token(word), [word], "{word:?} must stay whole");
        }
        // The documented splits still work.
        assert_eq!(nlp.split_token("بهش"), ["به", "او"]);
        assert_eq!(nlp.split_token("کتاب\u{200C}ها"), ["کتاب", "ها"]);
        // `توت` is mulberry, not `در` + `تو`.
        assert_eq!(nlp.process("توت را خوردم").tokens, ["توت", "را", "خوردم"]);
        assert_eq!(nlp.process("بهم گفت").formal_text, "به من گفت");
    }

    #[test]
    fn formal_text_keeps_the_spans_normalize_preserved() {
        // The detokenizer puts a space after each `:`, `/`, `-` and `@` (a URL
        // becomes `https: / / a. b`, an e-mail `info @ a. com`, a time `۱۲: ۳۰`),
        // so only the words that are actually respelled are replaced and the rest
        // of the text stays as `normalized_text` has it.
        let nlp = Pipeline::create(true, true, true);
        let formal = |text: &str| nlp.process(text).formal_text;
        for text in [
            "https://rishe.ir/a-b_c?q=1",
            "info@example.com",
            "v1.0.4",
            "C++",
        ] {
            let doc = nlp.process(text);
            assert_eq!(doc.formal_text, doc.normalized_text, "{text:?}");
        }
        assert_eq!(formal("12:30"), "۱۲:۳۰");
        // The respelling still runs, including next to a span it must not touch.
        assert_eq!(formal("بالاست"), "بالا است");
        assert_eq!(formal("کتابست"), "کتاب است");
        assert_eq!(
            formal("بهم گفت https://a.b/x-y بالاست"),
            "به من گفت https://a.b/x-y بالا است"
        );
        // With `formalize` off the text must not come from the detokenizer either.
        let opts = ProcessOptions {
            formalize: false,
            ..ProcessOptions::default()
        };
        let doc = nlp.process_with("https://a.com/x\n12:30", &opts);
        assert_eq!(doc.formal_text, doc.normalized_text);
    }

    #[test]
    fn colloquial_raftan_and_amadan_formalize() {
        let nlp = Pipeline::create(true, true, true);
        for (input, want_formal, want_lemma) in [
            ("میره", "می\u{200C}رود", "رفت"),
            ("میاد", "می\u{200C}آید", "آمد"),
            ("می\u{200C}آد", "می\u{200C}آید", "آمد"),
            ("نمیاد", "نمی\u{200C}آید", "آمد"),
            ("میام", "می\u{200C}آیم", "آمد"),
            ("میای", "می\u{200C}آیی", "آمد"),
            ("میاین", "می\u{200C}آیید", "آمد"),
            ("می\u{200C}آین", "می\u{200C}آیید", "آمد"),
            ("می\u{200C}آن", "می\u{200C}آیند", "آمد"),
            // Informal-stem verbs formerly shadowed by 0/0 rows in nouns.tsv.
            ("میده", "می\u{200C}دهد", "داد"),
            ("میدن", "می\u{200C}دهند", "داد"),
            ("میدی", "می\u{200C}دهی", "داد"),
            ("میرین", "می\u{200C}روید", "رفت"),
            ("میشینه", "می\u{200C}نشیند", "نشست"),
            ("میمونه", "می\u{200C}ماند", "ماند"),
            ("میمونی", "می\u{200C}مانی", "ماند"),
            ("نمیده", "نمی\u{200C}دهد", "داد"),
            ("نمیدن", "نمی\u{200C}دهند", "داد"),
            ("نمیدی", "نمی\u{200C}دهی", "داد"),
            ("بتونی", "بتوانی", "توانست"),
            ("بذاره", "بگذارد", "گذارد"),
            ("بشینی", "بنشینی", "نشست"),
            ("بگم", "بگویم", "گفت"),
            ("بگه", "بگوید", "گفت"),
            ("بگی", "بگویی", "گفت"),
            // Regular-stem colloquial and ZWNJ-less formal verbs vetoed from nouns.tsv.
            ("میدانه", "می\u{200C}داند", "دانست"),
            ("میرسن", "می\u{200C}رسند", "رسید"),
            ("ببینن", "ببینند", "دید"),
            ("بخوره", "بخورد", "خورد"),
            ("بشکنه", "بشکند", "شکست"),
            ("بیاره", "بیاورد", "آورد"),
            ("میکنم", "می\u{200C}کنم", "کرد"),
            ("میدانم", "می\u{200C}دانم", "دانست"),
            ("میگوید", "می\u{200C}گوید", "گفت"),
            ("نمیآید", "نمی\u{200C}آید", "آمد"),
        ] {
            let doc = nlp.process(input);
            assert_eq!(doc.formal_text, want_formal, "formal({input:?})");
            assert_eq!(doc.lemmas, [want_lemma], "lemma({input:?})");
        }
        // Formal lookalikes stay untouched.
        assert_eq!(nlp.process("میان").formal_text, "میان");
        assert_eq!(nlp.process("می\u{200C}آیم").formal_text, "می\u{200C}آیم");
        assert_eq!(nlp.process("میناوند").formal_text, "میناوند");
        // Formal 3sg verbs must not re-split onto shorter informal stems.
        for formal in [
            "می\u{200C}خواند",
            "نمی\u{200C}خواند",
            "بخواند",
            "می\u{200C}دید",
            "نمی\u{200C}دید",
        ] {
            assert_eq!(
                nlp.process(formal).formal_text,
                formal,
                "formal({formal:?})"
            );
        }
        assert_eq!(nlp.process("میخواند").formal_text, "می\u{200C}خواند");
        assert_eq!(nlp.process("می\u{200C}رید").formal_text, "می\u{200C}روید");
        // Ezafe attaches to `کتاب`, not `یک`, in both colloquial and formal forms.
        for s in ["یک کتاب خوب می\u{200C}خونه", "یک کتاب خوب می\u{200C}خواند"]
        {
            let doc = nlp.process(s);
            assert_eq!(doc.formal_text, "یک کتاب خوب می\u{200C}خواند");
            assert_eq!(doc.ezafe_markers, [false, true, false, false], "{s:?}");
        }
        // Glided ا-initial verbs, separable-preverb verbs, and formal verb/noun guards.
        assert_eq!(nlp.morphology.lemmatize("بیفتم"), "افتاد");
        assert_eq!(nlp.morphology.lemmatize("نیفتادم"), "افتاد");
        assert_eq!(nlp.morphology.lemmatize("بیندازم"), "انداخت");
        assert_eq!(nlp.morphology.lemmatize("برمی\u{200C}گردم"), "برگشت");
        assert_eq!(nlp.morphology.lemmatize("برنگشتم"), "برگشت");
        assert_eq!(nlp.morphology.lemmatize("بازنگشت"), "بازگشت");
        assert!(nlp.conjugate("بیفتم").is_some());
        assert!(nlp.conjugate("بازنیامدم").is_some());
        assert!(nlp.conjugate("میدان").is_none());
        assert!(nlp.conjugate("میسر").is_none());
        assert_eq!(nlp.process("نروم").formal_text, "نروم");
        assert_eq!(nlp.process("ندوم").formal_text, "ندوم");
        // Past-only verbs (no present stem) must not over-stem as nouns.
        assert_eq!(nlp.stem("جهیدیم"), "جهید");
        assert_eq!(nlp.stem("بریدیم"), "برید");
        // Omitted clitic lookalikes (`توت`, `بهت`, `ازمون`) still strip noun suffixes.
        assert_eq!(nlp.morphology.lemmatize("توتها"), "توت");
        assert_eq!(nlp.stem("توتش"), "توت");
        assert_eq!(nlp.split_token("توتها"), ["توت", "ها"]);
        // Non-participle nouns with ZWNJ clitics keep their noun lemma.
        assert_eq!(nlp.morphology.lemmatize("آماده\u{200C}ام"), "آماده");
        assert_eq!(nlp.morphology.lemmatize("رشته\u{200C}ام"), "رشته");
        assert_eq!(
            dates::parse("۱۲ مرداد\u{200C}ماه ۱۴۰۲"),
            dates::Jalali::new(1402, 5, 12)
        );
        assert_eq!(transliterate::to_tajik("\u{0643}تاب"), "ктоб");
    }

    #[test]
    fn lexicalized_nouns_ending_in_he_are_not_participle_stems() {
        // The stoplist keeps a noun from lemmatizing through a verb stem that only
        // looks like the rest of the word.
        let morph = morphology::MorphologyEngine::new();
        for (word, wrong) in [
            ("دانه", "دانست"),
            ("هسته", "بود"),
            ("آیه", "آمد"),
            ("گوشه", "گوشید"),
            ("سایه", "سایید"),
            ("پوشه", "پوشید"),
        ] {
            assert_ne!(
                morph.lemmatize(word),
                wrong,
                "{word:?} must not lemmatize to {wrong:?}"
            );
        }
        // Genuine participles still reduce to their verb.
        assert_eq!(morph.lemmatize("کرده"), "کرد");
        assert_eq!(morph.lemmatize("شده"), "شد");
    }

    #[test]
    fn test_spell() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.spell_suggest("سسلام", 1), ["سلام"]);
        assert_eq!(nlp.spell_correct("سسلام بر ششما"), "سلام بر شما");
    }

    #[test]
    fn test_stopwords() {
        assert!(stopwords::is_stopword("و"));
        assert!(!stopwords::is_stopword("کتاب"));
        assert_eq!(
            stopwords::remove_stopwords(vec!["و".to_string(), "کتاب".to_string()]),
            ["کتاب"]
        );
        // HashSet order changed from run to run; the list is sorted now.
        let words = stopwords::stopwords();
        assert!(words.len() > 100, "{} stopwords", words.len());
        assert!(
            words.windows(2).all(|pair| pair[0] <= pair[1]),
            "not sorted"
        );
    }

    #[cfg(feature = "models")]
    #[test]
    fn load_pack_accepts_a_plain_path() {
        // The signature takes any `Path`, since `to_string_lossy` would replace a
        // non-UTF-8 path with U+FFFD before the loader could open it.
        let mut nlp = Pipeline::create(true, true, true);
        let error = nlp
            .load_pack("pos", std::path::Path::new("missing-pack-dir"))
            .expect_err("a missing pack must fail");
        assert!(error.contains("not a directory"), "{error}");
    }

    #[test]
    fn a_clitic_form_is_not_a_noun_stem() {
        // `بهمین` ("to this") must not split as `بهم` + `ین`: `بهم` is a clitic
        // key the lexicon lists, which the attached-suffix loop would accept
        // as a stem. A clitic form is never a noun stem.
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(nlp.split_token("بهمین"), ["بهمین"]);

        // The clitic readings themselves must survive.
        assert_eq!(nlp.split_token("بهم"), ["به", "من"]);
        assert_eq!(nlp.split_token("ازم"), ["از", "من"]);
        assert_eq!(nlp.split_token("واسم"), ["برای", "من"]);

        // A real attached suffix still splits off a noun stem.
        assert_eq!(nlp.split_token("کتابم"), ["کتاب", "م"]);
        assert_eq!(nlp.split_token("کتاب\u{200C}ها"), ["کتاب", "ها"]);
        // But a word the lexicon knows stays whole, even when it looks like
        // `کتاب` + `ت`: `کتابت` is "calligraphy", and `توتم`/`بهتان`/`تومان`
        // likewise are not clitic-plus-suffix.
        for word in ["کتابت", "توتم", "بهتان", "تومان", "بهشت"] {
            assert_eq!(nlp.split_token(word), [word], "{word:?} must stay whole");
        }

        // A ZWNJ is where the morpheme boundary belongs, and these forms are
        // lexicon entries too, so the whole-word guard must not swallow them.
        let zwnj = '\u{200C}';
        for (word, expected) in [
            (format!("می{zwnj}فروش"), ["می", "فروش"]),
            (format!("می{zwnj}خوار"), ["می", "خوار"]),
            (format!("می{zwnj}گسار"), ["می", "گسار"]),
            (format!("می{zwnj}روم"), ["می", "روم"]),
            (format!("نمی{zwnj}دانم"), ["نمی", "دانم"]),
        ] {
            assert_eq!(nlp.split_token(&word), expected, "{word:?}");
        }
    }

    #[test]
    fn test_token_spans() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(
            nlp.tokenize_spans("سلام دنیا"),
            vec![("سلام".to_string(), 0, 8), ("دنیا".to_string(), 9, 17)]
        );
        assert_eq!(
            nlp.tokenize_char_spans("سلام دنیا"),
            vec![("سلام".to_string(), 0, 4), ("دنیا".to_string(), 5, 9)]
        );

        // Walking the tokens must give the same character offsets as counting the
        // prefix of every token independently.
        let text = "سلام😊 دنیا\u{00A0}۱۲۳ (خوب)";
        let expected: Vec<_> = Tokenizer::tokenize(text)
            .into_iter()
            .map(|token| {
                (
                    token.text.to_owned(),
                    text[..token.start].chars().count(),
                    text[..token.end].chars().count(),
                )
            })
            .collect();
        assert_eq!(nlp.tokenize_char_spans(text), expected);

        // The walk assumes the tokenizer hands back rising, char-aligned byte
        // offsets: it slices `text[byte_end..token.start]`, which panics on a
        // repeat, a reversal or a mid-character index. Random-ish input over the
        // characters that tokenize specially is the cheap way to hold that.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let alphabet: Vec<char> =
            "ابپتثجچدذرزژسشصضطظعغفقکگلمنوهیaZ09 .,!?-()[]{}«»\u{200C}\u{200D}\u{00A0}\t\n\u{0640}😊۰①".chars().collect();
        for _ in 0..500 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = (seed >> 33) as usize % 24;
            let mut sample = String::new();
            for _ in 0..len {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                sample.push(alphabet[(seed >> 33) as usize % alphabet.len()]);
            }
            let chars: Vec<char> = sample.chars().collect();
            for (token, start, end) in nlp.tokenize_char_spans(&sample) {
                let slice: String = chars
                    .get(start..end)
                    .unwrap_or_else(|| panic!("span {start}..{end} outside {sample:?}"))
                    .iter()
                    .collect();
                assert_eq!(slice, token, "{sample:?}");
            }
        }
    }

    #[test]
    fn formalizing_keeps_every_word_and_its_meaning() {
        // These table rows dropped `را`/`کار`/`هم`, or swapped the meaning
        // (`سیا` -> `سیاه`, `می‌شستم` -> `می‌نشستم`).
        let nlp = Pipeline::create(true, true, true);
        for (text, kept) in [
            ("آنرا دیدم", "آنرا "),
            ("سازمان سیا", " سیا"),
            ("می\u{200C}شستم لباس", "می\u{200C}شستم "),
            ("بازم اومد", "بازم "),
        ] {
            let formal = nlp.process(text).formal_text;
            assert!(
                formal.contains(kept) && !formal.contains("سیاه"),
                "{text:?} became {formal:?}"
            );
        }
    }

    #[test]
    fn present_stems_and_the_ey_glide_are_right() {
        let nlp = Pipeline::create(true, true, true);
        let first = |verb: &str| {
            let f = nlp.conjugate(verb).expect("known verb");
            [f.present, f.subjunctive, f.negative_past].map(|forms| forms[0].clone())
        };
        assert_eq!(first("ایستاد"), ["می\u{200C}ایستم", "بایستم", "نایستادم"]);
        assert_eq!(first("دوخت"), ["می\u{200C}دوزم", "بدوزم", "ندوختم"]);
        assert_eq!(first("زیست"), ["می\u{200C}زیم", "بزیم", "نزیستم"]);
        assert_eq!(first("کشید"), ["می\u{200C}کشم", "بکشم", "نکشیدم"]);
        assert_eq!(first("گذاشت"), ["می\u{200C}گذارم", "بگذارم", "نگذاشتم"]);
        assert_eq!(first("کند"), ["می\u{200C}کنم", "بکنم", "نکندم"]);
    }

    #[test]
    fn test_lemmatize_verb() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(
            nlp.lemmatize_verb("می‌روم"),
            ("رفت".to_string(), Some("رو".to_string()))
        );
        assert_eq!(nlp.lemmatize_verb("کتاب"), ("کتاب".to_string(), None));
    }

    #[test]
    fn a_noun_ending_in_heh_keeps_its_own_lemma() {
        // Accepting any verb stem as a participle would read `شماره` (`شمار`)
        // and `کافه` (`کاف`) as participles and turn them into the
        // unrelated past stems `شمرد`/`کافت`. A participle is PAST stem + `ه`.
        let nlp = Pipeline::create(true, true, true);
        let lemma = |word: &str| {
            nlp.process(word)
                .lemmas
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        for noun in ["شماره", "کافه", "نامه", "دانه", "خانه", "باده", "لانه"]
        {
            assert_eq!(lemma(noun), noun, "{noun} was re-lemmatized");
            assert_eq!(nlp.stem(noun), noun, "{noun} was stemmed away");
        }
        // Genuine past participles still reduce to their verb.
        for (participle, expected) in [("آزموده", "آزمود"), ("آسوده", "آسود"), ("آشفته", "آشفت")]
        {
            assert_eq!(lemma(participle), expected, "{participle}");
        }
    }

    #[test]
    fn a_stem_in_the_table_whole_is_not_a_stem_plus_an_ending() {
        // `ترساند` is the past stem of the causative `ترساندن`, but its final `د`
        // read as a 3sg present ending left `ترسان`, a form of `ترسید`: a different
        // verb with a different present stem (`می‌ترسانم` vs `می‌ترسم`).
        let nlp = Pipeline::create(true, true, true);
        let lemma = |word: &str| {
            nlp.process(word)
                .lemmas
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        assert_eq!(lemma("ترساند"), "ترساند");
        assert_eq!(lemma("ترسید"), "ترسید");
        assert_eq!(lemma("ترساندم"), "ترساند");
        assert_eq!(lemma("ترسیدم"), "ترسید");
    }

    #[test]
    fn test_ngrams() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(
            nlp.ngrams("این یک متن", 1, 2).unwrap(),
            vec!["این", "یک", "متن", "این یک", "یک متن"]
        );
        assert!(nlp.ngrams("x", 0, 1).is_err());
        assert!(nlp.ngrams("x", 2, 1).is_err());
    }

    #[test]
    fn process_keeps_newline_sentence_boundaries() {
        // Sentences are split before detokenizing, which turns newlines into
        // spaces; otherwise this would be one sentence instead of two.
        let nlp = Pipeline::create(true, true, true);
        let text = "سطر اول\nسطر دوم";
        let doc = nlp.process(text);
        assert_eq!(doc.sentences, ["سطر اول", "سطر دوم"]);
        // And it agrees with splitting the text directly.
        assert_eq!(
            doc.sentences,
            SentenceSplitter::split(text)
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        );
        // A blank line separates too, and does not leave an empty sentence.
        assert_eq!(nlp.process("خط یک\n\nخط سه").sentences, ["خط یک", "خط سه"]);
    }

    #[test]
    fn ngrams_refuses_a_wide_range() {
        // `max_n` tracking the token count made the output cubic in the input:
        // a 2000-word text at `max_n = 2000` built 6.7 GB of strings over 153 s.
        // The cap is checked before any work, so a short text proves it and
        // fails fast if the check is ever removed.
        let nlp = Pipeline::create(true, true, true);
        let text = "کتاب خوب است";
        let error = nlp
            .ngrams(text, 1, 2000)
            .expect_err("a range past the cap must be refused");
        assert!(error.contains("max_n must be at most"), "{error}");
        assert!(nlp.ngrams(text, 1, MAX_NGRAM).is_ok());
        assert!(nlp.ngrams(text, MAX_NGRAM + 1, MAX_NGRAM + 1).is_err());
        // The cap and the existing range check compose: a reversed range past
        // the cap still reports the range problem first.
        assert!(nlp.ngrams(text, 3, 2).is_err());
    }

    #[test]
    fn test_mask() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(
            nlp.mask(
                "به https://a.b و info@a.co ایمیل بزن",
                &["url".to_string(), "email".to_string()],
                None,
            )
            .unwrap(),
            "به <URL> و <EMAIL> ایمیل بزن"
        );
        assert_eq!(
            nlp.mask("این کتاب است", &["stopwords".to_string()], Some("[MASK]"),)
                .unwrap(),
            "[MASK] کتاب [MASK]"
        );
        assert!(nlp.mask("x", &["bogus".to_string()], None).is_err());
        assert_eq!(nlp.mask("x", &[], None).unwrap(), "x");
        let default: Vec<String> = crate::maskers::DEFAULT_MASKERS
            .iter()
            .map(|name| name.to_string())
            .collect();
        // The default chain must not delete the placeholders it just wrote:
        // `html` would read `<URL>` as a tag and `non_persian`/`punctuation` would
        // eat its letters, leaving the text empty after masking.
        assert_eq!(
            nlp.mask("به https://a.b و info@a.co برو", &default, None)
                .unwrap(),
            "به <URL> و <EMAIL> برو"
        );
    }

    #[test]
    fn test_normalize_with() {
        let nlp = Pipeline::create(true, true, true);
        assert_eq!(
            nlp.normalize_with("1𝟮3٤٥⓺", &["digits".to_string()])
                .unwrap(),
            "۱۲۳۴۵۶"
        );
        assert_eq!(
            nlp.normalize_with(
                "سلام(دنیا) ! می روم",
                &[
                    "punctuation".to_string(),
                    "punctuation_spacing".to_string(),
                    "verbal_spacing".to_string(),
                ],
            )
            .unwrap(),
            "سلام (دنیا)! می‌روم"
        );
        assert!(nlp.normalize_with("x", &["bogus".to_string()]).is_err());
    }

    #[test]
    fn presentation_forms_reach_the_lexicon() {
        // Persian from a PDF arrives in Arabic presentation forms, so the
        // default normalizer must fold them, or the tokenizer gets letters no
        // lexicon or lemma table can match.
        let nlp = Pipeline::create(true, true, true);
        let book = "\u{FED9}\u{FE95}\u{FE8D}\u{FE8F} \u{FEA5}\u{FEED}\u{FE8F}";
        assert_eq!(nlp.normalize_with(book, &[]).unwrap(), "کتاب خوب");
        assert_eq!(nlp.process(book).tokens, ["کتاب", "خوب"]);
        // Teh marbuta and heh goal spell the Persian `ه`.
        assert_eq!(nlp.normalize_with("ة ہ", &[]).unwrap(), "ه ه");
    }

    #[test]
    fn zwnj_affix_fix_survives_a_rejected_prefix() {
        // `"قدیمی"` ends in the `"می"` of the prefix rule, so `"می "` matched
        // and was rejected as a prefix — but it had eaten the space `" ها"`
        // needs, so the suffix was never fixed.
        let nlp = Pipeline::create(true, true, true);
        let fixed = |text: &str| nlp.normalize_with(text, &[]).unwrap();
        assert_eq!(fixed("قدیمی ها"), "قدیمی\u{200C}ها");
        assert_eq!(fixed("علمی تر"), "علمی\u{200C}تر");
        assert_eq!(fixed("سمی ها"), "سمی\u{200C}ها");
        // The control case never relied on the fix.
        assert_eq!(fixed("کتاب ها"), "کتاب\u{200C}ها");
        // Longest match still wins over the shorter suffix.
        assert_eq!(fixed("کتاب های من"), "کتاب\u{200C}های من");
    }

    #[test]
    fn test_process_stages() {
        let nlp = Pipeline::create(true, true, true);
        let doc = nlp.process_with(
            "سلام دنیا.",
            &ProcessOptions {
                normalize: true,
                formalize: false,
                lemmatize: false,
                sentences: true,
                ezafe: false,
            },
        );
        assert_eq!(doc.tokens, ["سلام", "دنیا", "."]);
        assert_eq!(doc.lemmas, doc.tokens);
        assert_eq!(doc.sentences.len(), 1);
        assert!(doc.ezafe_markers.is_empty());
    }
}
