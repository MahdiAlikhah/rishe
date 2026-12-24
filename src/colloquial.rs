use crate::morphology::MorphologyEngine;
use crate::spell::word_frequency;
use fst::Map;
use std::borrow::Cow;

static INFORMAL_WORDS_FST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/informal_words.fst"));
static INFORMAL_VERBS_FST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/informal_verbs.fst"));

/// Whether `stem` is a fused preposition+pronoun form rather than a noun stem.
///
/// The splitter and the stemmer both strip `ATTACHED_NOUN_SUFFIXES`, and both
/// must refuse a clitic form: `بهمین` is not `بهم` + `ین`.
pub(crate) fn is_clitic_key(stem: &str) -> bool {
    FUSED_PREP_CLITICS.iter().any(|&(colloq, _)| colloq == stem)
}

/// Result of formalizing one colloquial token.
pub enum ExpandedTokens<'a> {
    /// One formal token.
    Single(Cow<'a, str>),
    /// Two formal tokens, e.g. a preposition plus its pronoun clitic.
    Pair(Cow<'a, str>, Cow<'a, str>),
}

// `توت` ("mulberry"), `بهت` ("shock"), and `ازمون` ("exam") are ordinary nouns,
// so they are omitted here rather than guarded in a separate lookalike list.
pub(crate) const FUSED_PREP_CLITICS: &[(&str, (&str, &str))] = &[
    ("بهم", ("به", "من")),
    ("بهش", ("به", "او")),
    ("بهمون", ("به", "ما")),
    ("بهتون", ("به", "شما")),
    ("بهشون", ("به", "آن\u{200C}ها")),
    ("ازم", ("از", "من")),
    ("ازت", ("از", "تو")),
    ("ازش", ("از", "او")),
    ("ازتون", ("از", "شما")),
    ("ازشون", ("از", "آن\u{200C}ها")),
    ("توم", ("در", "من")),
    ("توش", ("در", "آن")),
    ("توشون", ("در", "آن\u{200C}ها")),
    ("باهام", ("با", "من")),
    ("باهات", ("با", "تو")),
    ("باهاش", ("با", "او")),
    ("باهامون", ("با", "ما")),
    ("باهاتون", ("با", "شما")),
    ("باهاشون", ("با", "آن\u{200C}ها")),
    ("واسم", ("برای", "من")),
    ("واست", ("برای", "تو")),
    ("واسش", ("برای", "او")),
    ("واسمون", ("برای", "ما")),
    ("واستون", ("برای", "شما")),
    ("واسشون", ("برای", "آن\u{200C}ها")),
];

/// Copula lookalikes that the whole-word guard does not already cover.
///
/// The guard rejects any token the lexicon knows, which covers 7 of the 8 former
/// entries here; `کاست` is the one the lexicon does not list.
// Whole words that end in `ست` but are never a stem plus the copula. `است` and
// `نیست` are the copula itself; the rest are words whose `ست` is not a suffix.
const NON_COPULA_STEMS: &[&str] = &["کاست", "است", "نیست", "چیست", "هست"];

const COLLOQUIAL_NOUN_SUFFIXES: &[(&str, &str)] = &[
    ("\u{200C}هامون", "\u{200C}هایمان"),
    ("\u{200C}هاتون", "\u{200C}هایتان"),
    ("\u{200C}هاشون", "\u{200C}هایشان"),
    ("هامون", "\u{200C}هایمان"),
    ("هاتون", "\u{200C}هایتان"),
    ("هاشون", "\u{200C}هایشان"),
    ("مون", "مان"),
    ("تون", "تان"),
    ("شون", "شان"),
];

const COLLOQUIAL_VERB_ENDINGS: &[(&str, &str)] = &[
    ("یم", "یم"),
    ("ین", "ید"),
    ("ید", "ید"),
    ("م", "م"),
    ("ی", "ی"),
    ("ه", "د"),
    ("ن", "ند"),
    ("ند", "ند"),
];

/// `to_formal` recurses once per stripped noun suffix and the recursion cannot be
/// bounded any other way, so a long token overflows the stack and aborts the
/// process. Real words are far shorter than this.
const MAX_FORMALIZE_LEN: usize = 64;

/// Colloquial-to-formal converter backed by bundled FSTs.
pub struct ColloquialConverter {
    informal_words: Map<&'static [u8]>,
    informal_verb_stems: Map<&'static [u8]>,
}

impl ColloquialConverter {
    /// Build the converter from the FSTs bundled at compile time.
    pub fn new() -> Self {
        Self {
            informal_words: Map::new(INFORMAL_WORDS_FST).expect("Corrupted informal_words.fst"),
            informal_verb_stems: Map::new(INFORMAL_VERBS_FST)
                .expect("Corrupted informal_verbs.fst"),
        }
    }

    /// Formalize one token: fused preposition pronouns and copulas expand to two
    /// tokens, the rest to one.
    #[inline]
    pub fn expand_and_formalize<'a>(
        &self,
        token: &'a str,
        morph: &MorphologyEngine,
    ) -> ExpandedTokens<'a> {
        for &(colloq, (prep, pron)) in FUSED_PREP_CLITICS {
            if token == colloq {
                return ExpandedTokens::Pair(Cow::Borrowed(prep), Cow::Borrowed(pron));
            }
        }
        if let Some((stem, copula)) = self.try_split_copula(token, morph) {
            return ExpandedTokens::Pair(stem, Cow::Borrowed(copula));
        }
        ExpandedTokens::Single(self.to_formal(token, morph))
    }

    /// Map a colloquial word or verb form to its formal form, returning the input
    /// when nothing matches.
    #[inline]
    pub fn to_formal<'a>(&self, token: &'a str, morph: &MorphologyEngine) -> Cow<'a, str> {
        if token.len() > MAX_FORMALIZE_LEN {
            return Cow::Borrowed(token);
        }
        if let Some(packed) = self.informal_words.get(token) {
            return MorphologyEngine::unpack_lemma(packed, token);
        }
        if morph.is_known_noun(token) {
            return Cow::Borrowed(token);
        }
        if let Some(v) = self.try_convert_colloquial_verb(token, morph) {
            return Cow::Owned(v);
        }
        if let Some(n) = self.try_convert_colloquial_noun(token, morph) {
            return n;
        }
        Cow::Borrowed(token)
    }

    fn try_split_copula<'a>(
        &self,
        token: &'a str,
        morph: &MorphologyEngine,
    ) -> Option<(Cow<'a, str>, &'static str)> {
        if NON_COPULA_STEMS.contains(&token) {
            return None;
        }
        // An explicit informal mapping beats a guessed split: `تونست` is
        // recorded as `توانست`, and splitting it gives the nonsense `تون است`.
        if self.informal_words.get(token).is_some() {
            return None;
        }
        // `است`, `دست`, `هست`, `نیست`, `درست`, `مست` are ordinary words that happen
        // to end in `ست`, and 732 lexicon entries do the same. Splitting them yields
        // nonsense (`دست` -> `ده است`), and the lexicon's `ا`/`دره`/`مه` entries
        // otherwise make almost any stem look like a word. A whole word that is in
        // the lexicon is the word, not a stem plus a copula.
        if morph.is_known_noun(token) {
            return None;
        }
        // `توانست`, `دانست`, `زیست` end in `ست` and are verbs, not a stem plus a
        // copula. Their stems (`توان`, `دان`, `زی`) are nouns, so the lexicon
        // check above cannot tell them apart; the verb table can.
        if morph.is_verb_form(token) {
            return None;
        }
        if let Some(base) = token.strip_suffix("\u{200C}ست") {
            let formal = self.to_formal(base, morph);
            if morph.is_known_noun(&formal) {
                return Some((formal, "است"));
            }
        }
        // The contraction drops the `ا` of `است` (`کتابست` = `کتاب` + `است`), so
        // the stem is the base exactly as written, whatever it ends in. Appending a
        // `ه` invented a different word instead (`کتابست` -> `کتابه است`,
        // `عالیست` -> `عالیه است`), and because the lexicon holds one-off junk
        // entries the invented word was accepted almost every time.
        if let Some(base) = token.strip_suffix("ست") {
            if base.is_empty() {
                return None;
            }
            // `کلاست` is `کلاس` + `ت`, not `کلا` + `است`: when dropping only the
            // `ت` leaves the commoner word, the `س` belongs to it.
            if word_frequency(&token[..token.len() - 'ت'.len_utf8()]) > word_frequency(base) {
                return None;
            }
            let formal = self.to_formal(base, morph);
            if morph.is_known_noun(&formal) {
                return Some((formal, "است"));
            }
        }
        None
    }

    fn try_convert_colloquial_verb(&self, token: &str, morph: &MorphologyEngine) -> Option<String> {
        let (formal_prefix, body) = if let Some(r) = token
            .strip_prefix("نمی\u{200C}")
            .or_else(|| token.strip_prefix("نمی"))
        {
            ("نمی\u{200C}", r)
        } else if let Some(r) = token
            .strip_prefix("می\u{200C}")
            .or_else(|| token.strip_prefix("می"))
        {
            ("می\u{200C}", r)
        } else {
            let r = token.strip_prefix('ب')?;
            ("ب", r)
        };

        // Already a formal 3sg verb (`خوان` + `د`, `دید`, `خواند`): do not re-split
        // its trailing `ند`/`ید` onto a shorter informal stem (`می‌خواند` -> `می‌خواهند`,
        // `می‌دید` -> `می‌دهید`). `رید` stays colloquial (`می‌رید` -> `می‌روید`).
        let formal_3sg = body != "رید"
            && (morph.present_stem(body).is_some()
                || body.strip_suffix('د').is_some_and(|s| {
                    morph.is_known_verb_stem(s) && self.informal_verb_stems.get(s).is_none()
                }));
        if formal_3sg {
            return (!token.starts_with(formal_prefix))
                .then(|| format!("{}{}", formal_prefix, body));
        }

        for &(colloq_end, formal_end) in COLLOQUIAL_VERB_ENDINGS {
            if let Some(cand_stem) = body.strip_suffix(colloq_end) {
                if cand_stem.is_empty() {
                    continue;
                }
                if let Some(packed) = self.informal_verb_stems.get(cand_stem) {
                    let formal_stem = MorphologyEngine::unpack_lemma(packed, cand_stem);
                    return Some(format!("{}{}{}", formal_prefix, formal_stem, formal_end));
                }
                // `می‌رفته` is a past participle; only a present stem takes the
                // colloquial `ه` for `د` (`می‌کنه`).
                if colloq_end == "ه" && morph.is_past_stem(cand_stem) {
                    continue;
                }
                if morph.is_known_verb_stem(cand_stem) {
                    return Some(format!("{}{}{}", formal_prefix, cand_stem, formal_end));
                }
            }
        }
        None
    }

    fn try_convert_colloquial_noun<'a>(
        &self,
        token: &'a str,
        morph: &MorphologyEngine,
    ) -> Option<Cow<'a, str>> {
        // Formal verbs ending in `وم` (`نروم`, `ندوم`, `شنوم`) must not hit the
        // colloquial `وم -> ام` noun rule.
        if morph.is_verb_form(token) {
            return None;
        }
        for &(colloq_suf, formal_suf) in COLLOQUIAL_NOUN_SUFFIXES {
            if let Some(stem) = token.strip_suffix(colloq_suf) {
                let formal_stem = self.to_formal(stem, morph);
                if morph.is_known_noun(&formal_stem) {
                    return Some(Cow::Owned(format!("{}{}", formal_stem, formal_suf)));
                }
            }
        }
        for &(c_end, f_end) in &[("ونه", "انه"), ("ون", "ان"), ("وم", "ام")] {
            if let Some(prefix) = token.strip_suffix(c_end) {
                if !prefix.is_empty() {
                    let cand = format!("{}{}", prefix, f_end);
                    if morph.is_known_noun(&cand) {
                        return Some(Cow::Owned(cand));
                    }
                }
            }
        }
        None
    }
}

impl Default for ColloquialConverter {
    fn default() -> Self {
        Self::new()
    }
}
