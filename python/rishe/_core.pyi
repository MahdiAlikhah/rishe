"""Type stubs for the compiled rishe._core extension."""

from os import PathLike
from typing import Dict, List, Optional, Tuple, Union

PathVariable = Union[str, PathLike]
"""A filesystem path accepted by the constructors: a str or an os.PathLike."""

DEFAULT_MASKERS: list[str]
"""Masker names applied by mask when maskers are omitted, in order."""

__version__: str
"""The rishe version, from the crate manifest at build time."""

class JalaliDate:
    """A date on the Jalali, solar Hijri, calendar.

    The constructor rejects dates that do not exist. Parsing and conversion
    return None instead of raising when the input is not valid.
    """
    def __init__(self, year: int, month: int, day: int) -> None:
        """Create a Jalali date, raising ValueError when it does not exist."""
        ...
    def __eq__(self, other: object) -> bool:
        """Compare by year, month and day, not by wrapper identity."""
        ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: "JalaliDate") -> bool: ...
    def __le__(self, other: "JalaliDate") -> bool: ...
    def __gt__(self, other: "JalaliDate") -> bool: ...
    def __ge__(self, other: "JalaliDate") -> bool: ...
    def __hash__(self) -> int: ...
    @staticmethod
    def parse(text: str) -> Optional["JalaliDate"]:
        """Parse a Jalali date, returning None when the text is not a date.

        Accepts ۱۴۰۲/۰۵/۱۲, 12-5-1402 with the day first when the year is last,
        and ۱۲ مرداد ۱۴۰۲.
        """
        ...
    @staticmethod
    def from_gregorian(
        year: int, month: int, day: int
    ) -> Optional["JalaliDate"]:
        """Convert a Gregorian date to Jalali, or None when it is invalid.

        The supported window is 560-03-20 through 3798-12-31.
        """
        ...
    @property
    def year(self) -> int:
        """Year of the date."""
        ...
    @property
    def month(self) -> int:
        """Month of the date, from 1 to 12."""
        ...
    @property
    def day(self) -> int:
        """Day of the month, starting at 1."""
        ...
    @property
    def iso(self) -> Optional[str]:
        """Gregorian date as a YYYY-MM-DD string, or None when conversion fails."""
        ...
    def to_gregorian(self) -> Optional[Tuple[int, int, int]]:
        """Return the Gregorian year, month and day, or None when conversion fails."""
        ...
    def format_persian(self) -> str:
        """Format as a Persian month-name date such as ۱۲ مرداد ۱۴۰۲."""
        ...
    def format_numeric(self) -> str:
        """Format as a Persian-digit date such as ۱۴۰۲/۰۵/۱۲.

        A year of 1700 or more formats but does not parse back: :func:parse_date
        reads a four-digit numeric year that large as Gregorian, so it returns
        None there. Use :meth:format_persian, which names the month, for such a
        date.
        """
        ...

class TaggedToken:
    """One tagged span from a model: text, tag and character offsets."""
    def __init__(
        self,
        text: str,
        tag: str,
        start: int,
        end: int,
    ) -> None:
        """Build one from its fields, in order; the pipeline normally does this."""
        ...
    @property
    def text(self) -> str:
        """Text of the span."""
        ...
    @property
    def label(self) -> str:
        """Label of the span, the same value as tag."""
        ...
    @property
    def tag(self) -> str:
        """Task label of the span, such as a part-of-speech or ezafe tag."""
        ...
    @property
    def start(self) -> int:
        """Zero-based character offset where the span starts."""
        ...
    @property
    def end(self) -> int:
        """Character offset where the span ends, exclusive."""
        ...

class Entity:
    """One named entity: its text, label and character offsets."""
    def __init__(
        self,
        text: str,
        label: str,
        start: int,
        end: int,
    ) -> None:
        """Build one from its fields, in order; the pipeline normally does this."""
        ...
    @property
    def text(self) -> str:
        """Text of the entity, with words joined by single spaces."""
        ...
    @property
    def label(self) -> str:
        """Entity label, such as PER or LOC."""
        ...
    @property
    def start(self) -> int:
        """Zero-based character offset where the entity starts."""
        ...
    @property
    def end(self) -> int:
        """Character offset where the entity ends, exclusive."""
        ...

class Dependency:
    """One dependency arc: the word, its head and the relation."""
    def __init__(
        self,
        text: str,
        head: Optional[int],
        relation: str,
        start: int,
        end: int,
    ) -> None:
        """Build one from its fields, in order; the pipeline normally does this."""
        ...
    @property
    def text(self) -> str:
        """Text of the dependent word."""
        ...
    @property
    def head(self) -> Optional[int]:
        """Zero-based index of the head token, or None for the root."""
        ...
    @property
    def label(self) -> str:
        """Relation label, the same value as relation."""
        ...
    @property
    def relation(self) -> str:
        """Dependency relation label."""
        ...
    @property
    def start(self) -> int:
        """Zero-based character offset where the word starts."""
        ...
    @property
    def end(self) -> int:
        """Character offset where the word ends, exclusive."""
        ...

class ModelPack:
    """A task pack loaded from a directory: tokenizer, labels and ONNX model."""
    def __init__(self, path: PathVariable, task: Optional[str] = None) -> None:
        """Load a pack directory holding labels.json, tokenizer.json and model.onnx.

        task picks one head of a multi-task pack (such as "pos", "ner" or
        "ezafe"); a single-task pack needs none.

        Raises FileNotFoundError when the directory is missing, and ValueError
        when one of its files is missing or invalid.
        """
        ...
    def tags(self, text: str) -> List[TaggedToken]:
        """Tag text into spans, one per word, with character offsets.

        Input past max_len pieces is tagged in several passes. A word too long to
        fit at all is skipped; a call whose only word cannot fit raises ValueError.
        """
        ...
    def tags_batch(self, texts: List[str]) -> List[List[TaggedToken]]:
        """Tag many texts, one result per input."""
        ...
    def tags_from_words(self, words: List[str]) -> List[Tuple[str, str]]:
        """Tag pre-tokenized words, returning text and label pairs.

        Input past max_len pieces is tagged in several passes. A word too long to
        fit at all is skipped; a call whose only word cannot fit raises ValueError.
        """
        ...
    def entities(self, text: str) -> List[Entity]:
        """Return named entities by merging the token tags of text."""
        ...
    def entities_batch(self, texts: List[str]) -> List[List[Entity]]:
        """Return named entities for many texts, one result per input."""
        ...
    def sentence_vector(self, text: str) -> List[float]:
        """Return an L2-normalized, mean-pooled sentence embedding.

        Only meaningful for a sentence-encoder pack (``task`` of ``sentence``),
        such as an e5 export. Because the vector is unit length, cosine
        similarity is a plain dot product.

        Raises ValueError for text with no tokens or when the model returns a
        degenerate embedding.
        """
        ...
    def sentence_vectors(self, texts: List[str]) -> List[List[float]]:
        """Return one L2-normalized sentence vector per text, in input order.

        Only meaningful for a sentence-encoder pack (``task`` of ``sentence``).
        Raises ValueError for a text with no tokens, for a degenerate embedding,
        or when the pack is not a sentence encoder.
        """
        ...
    def score_pairs(self, query: str, passage: str) -> float:
        """Return a cross-encoder relevance logit for ``query`` and ``passage``.

        Only meaningful for a reranker pack (``task`` of ``rerank``). Higher is
        more relevant. The value is a raw logit, not a probability: compare it
        only against scores from the same pack, and only to order candidates.

        Use :meth:`sentence_vector` to fetch candidates; a cross-encoder cannot
        produce vectors itself.

        Raises ValueError for a pair with no tokens or when the model returns
        nothing.
        """
        ...
    def score_pairs_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Return one relevance logit per ``(query, passage)`` pair, in order.

        Same contract as :meth:`score_pairs`; raises ValueError when any pair has
        no tokens or the pack is not a reranker.
        """
        ...
    def labels(self) -> List[str]:
        """Return the label names the model can emit."""
        ...
    @property
    def task(self) -> str:
        """Task the pack was trained for, such as pos, ner, ezafe or depparse."""
        ...
    @property
    def max_len(self) -> int:
        """Maximum number of subword tokens the model accepts."""
        ...

class Embeddings:
    """Static word embeddings loaded from a .vec or .rvec file."""
    def __init__(self, path: PathVariable) -> None:
        """Load a word2vec or fastText .vec file or a compact .rvec file.

        Raises OSError when the file cannot be read or parsed.
        """
        ...
    def __len__(self) -> int:
        """Return the vocabulary size."""
        ...
    @property
    def dim(self) -> int:
        """Vector dimension."""
        ...
    @property
    def dtype(self) -> str:
        """Storage width of the file the vectors were loaded from: f32 or f16."""
        ...
    def contains(self, word: str) -> bool:
        """Return whether the word is in the vocabulary."""
        ...
    def vector(self, word: str) -> Optional[List[float]]:
        """Return the vector of the word, or None when it is out of vocabulary."""
        ...
    def similarity(self, first: str, second: str) -> Optional[float]:
        """Return cosine similarity of two words, or None when either is missing."""
        ...
    def sentence_vector(self, text: str) -> List[float]:
        """Return the mean of the in-vocabulary token vectors.

        Out-of-vocabulary tokens are skipped; a text with none gives a zero
        vector.
        """
        ...
    def sentence_vectors(self, texts: List[str]) -> List[List[float]]:
        """Return sentence vectors for many texts, one per input."""
        ...
    def sentence_similarity(self, first: str, second: str) -> float:
        """Return cosine similarity of two sentence vectors, 0.0 when either is empty."""
        ...
    def alignment_similarity(self, first: str, second: str) -> float:
        """Return word-alignment similarity, 0.0 when either has no known words.

        Matches each word to its closest word on the other side and averages the
        two directions. Unlike ``sentence_similarity`` it keeps track of which
        words line up, so a shared word is not diluted by extra words.
        """
        ...
    def most_similar(self, word: str, n: int = 5) -> List[Tuple[str, float]]:
        """Return up to n most similar words with scores, best first.

        The query word itself is excluded; an out-of-vocabulary word gives an
        empty list.
        """
        ...

class ProcessedDoc:
    """The result of processing one text through the pipeline."""
    def __init__(
        self,
        normalized_text: str,
        formal_text: str,
        sentences: List[str],
        tokens: List[str],
        lemmas: List[str],
        ezafe_markers: List[bool],
    ) -> None:
        """Build one from its fields, in order; the pipeline normally does this."""
        ...
    @property
    def normalized_text(self) -> str:
        """Normalized text the tokens were produced from."""
        ...
    @property
    def formal_text(self) -> str:
        """Normalized text with colloquial words respelled formally."""
        ...
    @property
    def sentences(self) -> List[str]:
        """Sentence strings in order; empty when the sentences stage is off."""
        ...
    @property
    def tokens(self) -> List[str]:
        """Word tokens after normalization and formalization."""
        ...
    @property
    def lemmas(self) -> List[str]:
        """Lemma of each token, in the same order and length as tokens.

        Equal to the tokens when the lemmatize stage is off.
        """
        ...
    @property
    def ezafe_markers(self) -> List[bool]:
        """For each token, whether an ezafe is predicted before the next token.

        The list has the same length as tokens; the last entry is always false.
        Empty when the ezafe stage is off.
        """
        ...

class Pipeline:
    """The Persian NLP pipeline: normalization, tokenization, morphology and models."""
    def __init__(
        self,
        unify_digits: bool = True,
        strip_diacritics: bool = True,
        fix_zwnj: bool = True,
        pos_pack: Optional[PathVariable] = None,
        ner_pack: Optional[PathVariable] = None,
        ezafe_pack: Optional[PathVariable] = None,
        depparse_pack: Optional[PathVariable] = None,
    ) -> None:
        """Create a pipeline.

        The boolean options configure the normalizer. Each pack path loads a
        model for that task; a pack of the wrong task raises ValueError.
        """
        ...
    def __call__(self, text: str) -> ProcessedDoc:
        """Process text with every stage, the same as process."""
        ...
    def process(
        self, text: str, stages: Optional[List[str]] = None
    ) -> ProcessedDoc:
        """Run the pipeline and return a ProcessedDoc.

        stages selects and orders the normalize, formalize, lemmatize, sentences
        and ezafe stages; omit it or pass an empty list for all of them. An
        unknown name raises ValueError.
        """
        ...
    def process_batch(self, texts: List[str]) -> List[ProcessedDoc]:
        """Process many texts, returning one ProcessedDoc per input."""
        ...
    def pos(self, text: str) -> List[TaggedToken]:
        """Return part-of-speech tagged tokens.

        Raises ValueError when no pos pack is loaded.
        """
        ...
    def ner(self, text: str) -> List[Entity]:
        """Return named entities.

        Raises ValueError when no ner pack is loaded.
        """
        ...
    def ezafe(self, text: str) -> List[TaggedToken]:
        """Return tokens tagged with ezafe markers.

        Raises ValueError when no ezafe pack is loaded.
        """
        ...
    def pos_batch(self, texts: List[str]) -> List[List[TaggedToken]]:
        """Return part-of-speech tags for many texts, one result per input."""
        ...
    def ner_batch(self, texts: List[str]) -> List[List[Entity]]:
        """Return named entities for many texts, one result per input."""
        ...
    def ezafe_batch(self, texts: List[str]) -> List[List[TaggedToken]]:
        """Return ezafe-tagged tokens for many texts, one result per input."""
        ...
    def depparse(self, text: str) -> List[Dependency]:
        """Return dependency arcs.

        Raises ValueError when no depparse pack is loaded.
        """
        ...
    def depparse_batch(self, texts: List[str]) -> List[List[Dependency]]:
        """Return dependency arcs for many texts, one result per input."""
        ...
    def normalize(self, text: str, stages: Optional[List[str]] = None) -> str:
        """Normalize text, optionally with an ordered list of operator names.

        Omit stages or pass an empty list for the full default normalizer; an
        unknown name raises ValueError.
        """
        ...
    def tokenize(
        self,
        text: str,
        join_verb_parts: bool = False,
        join_abbreviations: bool = False,
        separate_emoji: bool = False,
        replace_links: bool = False,
        replace_ids: bool = False,
        replace_emails: bool = False,
        replace_numbers: bool = False,
        replace_hashtags: bool = False,
    ) -> List[str]:
        """Tokenize into surface words without normalizing.

        Call normalize first or use process for normalized tokens. The options
        enable verb-part joining, abbreviation joining, emoji separation and
        replacement of links, ids, emails, numbers and hashtags.
        """
        ...
    def tokenize_spans(self, text: str) -> List[Tuple[str, int, int]]:
        """Return token, start and end triples with zero-based character offsets.

        The end offset is exclusive.
        """
        ...
    def sent_tokenize(self, text: str) -> List[str]:
        """Split text into sentences."""
        ...
    def mask(
        self, text: str, maskers: List[str], mask_token: Optional[str] = None
    ) -> str:
        """Mask or remove the parts of text selected by maskers.

        maskers is applied in order; an empty list returns the text unchanged
        and an unknown name raises ValueError. mask_token overrides the default
        replacement of every masker.
        """
        ...
    def number_to_words(self, value: Union[int, str]) -> str:
        """Return the Persian words for an int or a digit string.

        Raises ValueError for a string that is not a number, OverflowError for
        an int too large for i64, and TypeError for other types.
        """
        ...
    def ngrams(self, text: str, min_n: int = 1, max_n: int = 1) -> List[str]:
        """Return every n-gram from min_n to max_n, grouped by n in text order.

        Raises ValueError when min_n is zero or max_n is smaller than min_n.
        """
        ...
    def persianize(self, text: str) -> str:
        """Replace Persian loanwords with their first Persian alternative."""
        ...
    def to_tajik(self, text: str) -> str:
        """Transliterate Persian text to Tajik Cyrillic."""
        ...
    def to_persian(self, text: str) -> str:
        """Transliterate Tajik Cyrillic text to Persian."""
        ...
    def persianize_suggest(
        self, text: str
    ) -> List[Tuple[str, List[str], int, int]]:
        """Return loanword matches as word, alternatives, start and end.

        Offsets are zero-based character offsets; the end offset is exclusive.
        """
        ...
    def rake(self, text: str, n: int = 5, max_length: int = 3) -> List[str]:
        """Return up to n RAKE keywords; max_length caps the words in a phrase."""
        ...
    def textrank(
        self, text: str, n: int = 5, max_length: int = 3, window: int = 2
    ) -> List[str]:
        """Return up to n TextRank keywords.

        max_length caps the words in a phrase and window sets the co-occurrence
        window.
        """
        ...
    def keyboard_noise(self, text: str, seed: Optional[int] = None) -> str:
        """Return text with random keyboard typos.

        A seed makes the result reproducible; None picks a fresh seed.
        """
        ...
    def ocr_noise(self, text: str, seed: Optional[int] = None) -> str:
        """Return text with random OCR confusions.

        A seed makes the result reproducible; None picks a fresh seed.
        """
        ...
    def whitespace_noise(self, text: str, seed: Optional[int] = None) -> str:
        """Return text with random spacing and ZWNJ damage.

        A seed makes the result reproducible; None picks a fresh seed.
        """
        ...
    def lemmatize(self, word: str) -> str:
        """Return the lemma of a single word."""
        ...
    def lemmatize_verb(self, word: str) -> Tuple[str, Optional[str]]:
        """Return the lemma and its present stem, or None when it is not a verb."""
        ...
    def stem(self, word: str) -> str:
        """Return the stem of a single word."""
        ...
    def conjugate(self, verb: str) -> Optional[Dict[str, List[str]]]:
        """Return the forms of a verb keyed by tense, or None when it is unknown.

        The eight keys are past, negative_past, imperfective_past, present,
        negative_present, subjunctive, future and perfect; each list holds six
        persons, singular then plural.
        """
        ...
    def split_token(self, token: str) -> List[str]:
        """Split one token into its parts, such as a stem and a suffix."""
        ...
    def spell_suggest(self, word: str, n: int = 5) -> List[str]:
        """Return up to n spelling suggestions for a word, best first."""
        ...
    def spell_correct(self, text: str) -> str:
        """Correct misspelled words in text and return the corrected text."""
        ...
    def comparative(self, adj: str) -> str:
        """Return the comparative form of an adjective."""
        ...
    def superlative(self, adj: str) -> str:
        """Return the superlative form of an adjective."""
        ...
    def plural(self, noun: str) -> str:
        """Return the plural form of a noun."""
        ...
    def possessive(self, noun: str, person: int) -> Optional[str]:
        """Return the noun with a possessive suffix for a person index.

        The index runs from 0 to 5; an index outside that range gives None.
        """
        ...
    def is_stopword(self, word: str) -> bool:
        """Return whether the word is a stopword."""
        ...
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Return the tokens without stopwords, keeping order."""
        ...
    def stopwords(self) -> List[str]:
        """Return every stopword."""
        ...

# Private: the Rust hub and command line behind `rishe.hub` and `rishe.cli`.
def _hub_registry() -> Tuple[
    List[Tuple[str, str, str, str, int]],
    List[Tuple[str, str]],
    List[Tuple[str, str]],
    List[str],
]: ...
def _hub_cache_dir() -> str: ...
def _hub_pull(
    name: str, sha256: Optional[str] = None, filename: Optional[str] = None, force: bool = False
) -> str: ...
def _hub_cached(name: str) -> Optional[str]: ...
def _hub_info(name: str) -> Optional[Tuple[str, str, int, bool]]: ...
def _hub_remove(name: str) -> bool: ...
def _hub_unlock(name: str) -> bool: ...
def _hub_verify(name: str) -> bool: ...
def _run_cli(args: List[str]) -> int: ...
