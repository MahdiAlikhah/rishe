"""Classic Persian-NLP preprocessing classes.

These are the class names, option names and return shapes that existing Persian
NLP code is written against, implemented as thin wrappers over
:class:`rishe.Pipeline`:

    from rishe import Lemmatizer, Normalizer, WordTokenizer

They are a drop-in surface, not a byte-for-byte clone: Rishe compiles its
lexicons in, so the classic ``words_file``/``verbs_file`` constructor arguments
are rejected rather than silently ignored.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from ._core import Pipeline
from .api import pipeline as _pipe

__all__ = [
    "Normalizer",
    "WordTokenizer",
    "SentenceTokenizer",
    "Lemmatizer",
    "Stemmer",
    "TokenSplitter",
    "word_tokenize",
    "sent_tokenize",
]

# A link or an email address. `=` and `+` are symbols, but dropping them from
# `?a=1` gives a link that no longer works.
_ADDRESS = re.compile(
    r"((?:https?://|ftp://|www\.)\S+|[\w.%+-]+@[\w-]+(?:\.[\w-]+)+)", re.IGNORECASE
)


class Normalizer:
    """Normalizer with the classic option flags, backed by Rishe's operators."""

    def __init__(
        self,
        correct_spacing: bool = True,
        remove_diacritics: bool = True,
        remove_specials_chars: bool = True,
        decrease_repeated_chars: bool = True,
        persian_style: bool = True,
        persian_numbers: bool = True,
        unicodes_replacement: bool = True,
        seperate_mi: bool = True,
    ) -> None:
        self._correct_spacing = correct_spacing
        self._remove_diacritics = remove_diacritics
        self._remove_specials_chars = remove_specials_chars
        self._decrease_repeated_chars = decrease_repeated_chars
        self._persian_style = persian_style
        self._persian_numbers = persian_numbers
        self._seperate_mi = seperate_mi
        if not unicodes_replacement:
            raise NotImplementedError(
                "Normalizer always maps Arabic letters to Persian; use "
                "rishe.normalize(text, stages=[...]) to skip that step"
            )
        if not seperate_mi and correct_spacing:
            raise NotImplementedError(
                "correct_spacing also separates 'می' from the verb; pass "
                "correct_spacing=False or use rishe.normalize(text, stages=[...])"
            )
        self._pipe = _pipe()

    def normalize(self, text: str) -> str:
        # Build the stage list from the flags first. Running the default pipeline
        # here would apply the spacing step before the flags are consulted, which
        # silently makes `correct_spacing=False` a no-op.
        # `unicodes_replacement` is checked in `__init__` and raises when it is
        # off, so its two stages are always present.
        stages: List[str] = ["alphabet", "arabic_unicode"]
        if self._persian_style:
            stages.append("punctuation")
        if self._persian_numbers:
            stages.append("digits")
        if self._correct_spacing:
            stages.append("spacing")
        if self._decrease_repeated_chars:
            stages.append("repeated_letters")
        # `spacing` already ends with the verbal-spacing pass (`NormalizeOp::Spacing`
        # runs orthographic -> punctuation -> word -> verbal), so adding it again
        # here re-joined every word a second time for no change: it is idempotent,
        # and it was a third of the runtime.
        if self._seperate_mi and not self._correct_spacing:
            stages.append("verbal_spacing")
        text = self._pipe.normalize(text, stages)
        if self._remove_diacritics:
            text = self._pipe.mask(text, ["diacritics"])
        if self._remove_specials_chars:
            text = self.remove_specials_chars(text)
        return text

    def correct_spacing(self, text: str) -> str:
        return self._pipe.normalize(text, ["spacing"])

    def remove_diacritics(self, text: str) -> str:
        return self._pipe.mask(text, ["diacritics"])

    def remove_specials_chars(self, text: str) -> str:
        # Whitespace and format characters carry meaning — `\n` and `\t` separate
        # words, ZWJ joins an emoji, RLM sets the direction — so they stay.
        # One `unicodedata.category` call per *distinct* character, then a C-level
        # `translate`: the old loop asked for the category of every character,
        # which made this the slowest step of the whole compatibility normalizer.
        drop = {
            ch
            for ch in set(text)
            if not (
                ch.isspace()
                or unicodedata.category(ch) == "Cf"
                or not unicodedata.category(ch).startswith(("S", "C"))
            )
        }
        if not drop:
            # Nothing was removed, so any run of spaces is the caller's own.
            return text
        table = {ord(ch): None for ch in drop}
        # `split` on one group alternates text and address.
        kept = "".join(
            part if index % 2 else part.translate(table)
            for index, part in enumerate(_ADDRESS.split(text))
        )
        # Removing a symbol leaves a hole, and `کتاب © ۲۰۰۰` became `کتاب  ۲۰۰۰`.
        # Collapse the spaces only when spacing normalization is enabled.
        if self._correct_spacing:
            while "  " in kept:
                kept = kept.replace("  ", " ")
        return kept

    def decrease_repeated_chars(self, text: str) -> str:
        return self._pipe.normalize(text, ["repeated_letters"])

    def persian_style(self, text: str) -> str:
        return self._pipe.normalize(text, ["punctuation"])

    def persian_number(self, text: str) -> str:
        return self._pipe.normalize(text, ["digits"])

    def unicodes_replacement(self, text: str) -> str:
        return self._pipe.normalize(text, ["alphabet", "arabic_unicode"])

    def seperate_mi(self, text: str) -> str:
        return self._pipe.normalize(text, ["verbal_spacing"])

    def token_spacing(self, tokens: List[str]) -> List[str]:
        joined = self._pipe.normalize(
            " ".join(tokens), ["word_spacing", "verbal_spacing"]
        )
        return joined.split()


class WordTokenizer:
    """Word tokenizer with the classic option names."""

    def __init__(
        self,
        words_file: Optional[str] = None,
        verbs_file: Optional[str] = None,
        join_verb_parts: bool = True,
        join_abbreviations: bool = False,
        separate_emoji: bool = False,
        replace_links: bool = False,
        replace_ids: bool = False,
        replace_emails: bool = False,
        replace_numbers: bool = False,
        replace_hashtags: bool = False,
    ) -> None:
        if words_file is not None or verbs_file is not None:
            raise NotImplementedError(
                "Rishe compiles its lexicons in; custom words_file/verbs_file "
                "are not supported."
            )
        self.join_verb_parts = join_verb_parts
        self.join_abbreviations = join_abbreviations
        self.separate_emoji = separate_emoji
        self.replace_links = replace_links
        self.replace_ids = replace_ids
        self.replace_emails = replace_emails
        self.replace_numbers = replace_numbers
        self.replace_hashtags = replace_hashtags
        self._pipe = _pipe()

    def tokenize(self, text: str) -> List[str]:
        # The classic helper normalizes before tokenizing; keep that here so the
        # compatibility surface keeps its documented behaviour.
        return self._pipe.tokenize(
            self._pipe.normalize(text),
            join_verb_parts=self.join_verb_parts,
            join_abbreviations=self.join_abbreviations,
            separate_emoji=self.separate_emoji,
            replace_links=self.replace_links,
            replace_ids=self.replace_ids,
            replace_emails=self.replace_emails,
            replace_numbers=self.replace_numbers,
            replace_hashtags=self.replace_hashtags,
        )

    def __call__(self, text: str) -> List[str]:
        return self.tokenize(text)


class SentenceTokenizer:
    def __init__(self) -> None:
        self._pipe = _pipe()

    def tokenize(self, text: str) -> List[str]:
        return self._pipe.sent_tokenize(text)

    def __call__(self, text: str) -> List[str]:
        return self.tokenize(text)


class Lemmatizer:
    def __init__(
        self,
        words_file: Optional[str] = None,
        verbs_file: Optional[str] = None,
        joined_verb_parts: bool = True,
    ) -> None:
        if words_file is not None or verbs_file is not None:
            raise NotImplementedError(
                "Rishe compiles its lexicons in; custom words_file/verbs_file "
                "are not supported."
            )
        self._joined_verb_parts = joined_verb_parts
        self._pipe = _pipe()

    def lemmatize(self, word: str, pos: str = "") -> str:
        # `pos` selects the lemma space: a verb tag goes through the verb table,
        # anything else through the word lemma. Both `pos` and
        # `joined_verb_parts` used to be accepted and ignored, so
        # `lemmatize("کتاب", pos="V")` and `joined_verb_parts=False` changed
        # nothing at all.
        if pos and not pos.upper().startswith(("V", "AUX")):
            return self._pipe.lemmatize(word)
        lemma, present = self._pipe.lemmatize_verb(word)
        if self._joined_verb_parts and present:
            return f"{lemma}#{present}"
        return lemma


class Stemmer:
    def __init__(self, words_file: Optional[str] = None) -> None:
        if words_file is not None:
            raise NotImplementedError(
                "Rishe compiles its lexicons in; custom words_file is not supported."
            )
        self._pipe = _pipe()

    def stem(self, word: str) -> str:
        return self._pipe.stem(word)


class TokenSplitter:
    def __init__(self) -> None:
        self._pipe = _pipe()

    def split_token_words(self, token: str) -> List[Tuple[str, ...]]:
        # One tuple of the parts when the token splits, and an empty list when it
        # does not — the classic shape. `split_token` returns the token itself in
        # that case, so the length check is what distinguishes the two.
        parts = self._pipe.split_token(token)
        return [tuple(parts)] if len(parts) > 1 else []


def word_tokenize(text: str) -> List[str]:
    return WordTokenizer().tokenize(text)


def sent_tokenize(text: str) -> List[str]:
    return SentenceTokenizer().tokenize(text)
