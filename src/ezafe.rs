use crate::morphology::MorphologyEngine;

const EZAFE_PREPS: &[&str] = &[
    "روی",
    "زیر",
    "بالای",
    "پایین",
    "کنار",
    "پشت",
    "جلوی",
    "داخل",
    "توی",
    "نزد",
    "مانند",
    "مثل",
    "شبیه",
    "طبق",
];
const NON_EZAFE_HEADS: &[&str] = &[
    "از", "به", "با", "در", "بر", "تا", "برای", "را", "و", "یا", "اما", "ولی", "چون", "اگر", "که",
    "این", "آن", "هر", "هیچ",
];
const PRONOUNS: &[&str] = &["من", "تو", "او", "ما", "شما", "آن\u{200C}ها", "ایشان", "وی"];
const NUMERAL_HEADS: &[&str] = &[
    "سال",
    "ماه",
    "روز",
    "ساعت",
    "شماره",
    "صفحه",
    "فصل",
    "بخش",
    "مدل",
    "نسخه",
];

/// Rule-based ezafe marker prediction for pre-tokenized text.
pub struct RuleBasedEzafe;

impl RuleBasedEzafe {
    /// One flag per token: `true` where an ezafe marker is likely between that token and the next.
    pub fn predict(tokens: &[String], morph: &MorphologyEngine) -> Vec<bool> {
        let n = tokens.len();
        let mut ezafe = vec![false; n];
        if n < 2 {
            return ezafe;
        }

        for i in 0..(n - 1) {
            let curr = tokens[i].as_str();
            let next = tokens[i + 1].as_str();

            if curr.chars().all(|c| !c.is_alphabetic())
                || next.chars().all(|c| !c.is_alphabetic() && !c.is_numeric())
            {
                continue;
            }
            if NON_EZAFE_HEADS.contains(&curr)
                || NON_EZAFE_HEADS.contains(&next)
                || PRONOUNS.contains(&curr)
                || curr == "یک"
            {
                continue;
            }
            if matches!(next, "است" | "نیست" | "بود" | "شد")
                || next.starts_with("می\u{200C}")
                || next.starts_with("نمی\u{200C}")
            {
                continue;
            }
            // A bare past verb closes the phrase: `او کتاب خواند` is a noun and
            // its verb, not a noun with an ezafe before the verb.
            if morph.is_past_stem(&morph.lemmatize(next)) {
                continue;
            }
            if !morph.is_known_noun(curr)
                && (curr.ends_with('ش')
                    || curr.ends_with('م')
                    || curr.ends_with('ت')
                    || curr.ends_with("مان"))
            {
                continue;
            }
            if EZAFE_PREPS.contains(&curr) {
                ezafe[i] = true;
                continue;
            }
            if next.chars().next().is_some_and(|c| c.is_numeric()) {
                ezafe[i] = NUMERAL_HEADS.contains(&curr);
                continue;
            }
            // Suppress ezafe before compound-verb preverb + light verb (`علی کار می‌کند`).
            if i + 2 < n
                && matches!(
                    tokens[i + 2].as_str(),
                    "کرد" | "شد" | "می\u{200C}کند" | "می\u{200C}شود"
                )
            {
                continue;
            }
            if morph.is_known_noun(curr) || curr.ends_with("\u{200C}های") {
                ezafe[i] = true;
            }
        }
        ezafe
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn predict(text: &str) -> Vec<bool> {
        let morph = MorphologyEngine::new();
        let tokens: Vec<String> = crate::tokenizer::Tokenizer::tokenize(text)
            .into_iter()
            .map(|token| token.text.to_string())
            .collect();
        RuleBasedEzafe::predict(&tokens, &morph)
    }

    #[test]
    fn a_bare_past_verb_closes_the_phrase() {
        // Every known noun took an ezafe before the next token, so a noun and its
        // verb looked like a noun with an ezafe marker.
        assert_eq!(predict("او کتاب خواند"), [false, false, false]);
        assert_eq!(predict("او کتاب گفت"), [false, false, false]);
        assert_eq!(predict("من خانه رفتم"), [false, false, false]);
    }

    #[test]
    fn noun_adjective_keeps_its_ezafe() {
        assert_eq!(predict("کتاب خوب من"), [true, true, false]);
        assert_eq!(predict("روی میز"), [true, false]);
        assert_eq!(predict("یک کتاب خوب خواندم"), [false, true, false, false]);
        assert_eq!(
            predict("یک کتاب خوب می\u{200C}خواند"),
            [false, true, false, false]
        );
        assert_eq!(predict("کتاب یک نویسنده"), [true, false, false]);
        assert_eq!(predict("علی کار می\u{200C}کند"), [false, false, false]);
        assert_eq!(predict("علی ۵ کتاب خرید"), [false, false, false, false]);
        assert_eq!(predict("سال ۱۴۰۴"), [true, false]);
        assert_eq!(predict("او مطلب پنداشت"), [false, false, false]);
    }

    #[test]
    fn heads_that_never_take_an_ezafe() {
        assert_eq!(predict("از کتاب"), [false, false]);
        assert_eq!(predict("کتاب است"), [false, false]);
        assert_eq!(predict("کتاب"), [false]);
        assert_eq!(predict(""), Vec::<bool>::new());
    }
}
