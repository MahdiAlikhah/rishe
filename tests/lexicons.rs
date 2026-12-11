//! Rules every row of the bundled lexicons must follow.
//!
//! The code has tests; the data had none, so a cleanup that turned 93 broken
//! plurals (`کتب` -> `کتاب`) into identity rows, and an informal row that
//! rewrote the real verb `شست` into `نشست`, shipped unnoticed.
//! `scripts/accuracy.py --check` catches what a rule cannot: a lemma score drop.

use std::collections::HashSet;

struct Row {
    key: String,
    lemma: Option<String>,
}

/// Parse `data/<name>`, checking the format `build.rs` relies on: a key with no
/// whitespace, unique within the file, and a `u8` flags column last.
fn rows(name: &str, columns: &[usize]) -> Vec<Row> {
    let path = format!("{}/data/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).expect("lexicon file");
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (number, line) in text.lines().enumerate().map(|(i, l)| (i + 1, l)) {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let at = format!("{name}:{number}: {line:?}");
        assert!(columns.contains(&parts.len()), "{at}: wrong column count");
        let key = parts[0];
        assert!(
            !key.is_empty() && !key.chars().any(char::is_whitespace),
            "{at}: bad key"
        );
        assert!(seen.insert(key.to_string()), "{at}: duplicate key");
        assert!(
            parts[parts.len() - 1].parse::<u8>().is_ok(),
            "{at}: flags are not a u8"
        );
        out.push(Row {
            key: key.to_string(),
            lemma: (parts.len() == 3).then(|| parts[1].to_string()),
        });
    }
    out
}

#[test]
fn every_lexicon_row_is_well_formed() {
    rows("verbs.tsv", &[3]);
    rows("informal_words.tsv", &[3]);
    rows("informal_verbs.tsv", &[3]);
    rows("nouns.tsv", &[2, 3]);
}

#[test]
fn noun_lemmas_are_nouns() {
    let nouns = rows("nouns.tsv", &[2, 3]);
    let keys: HashSet<&str> = nouns.iter().map(|row| row.key.as_str()).collect();
    let mut lemma_rows = 0;
    for row in &nouns {
        let Some(lemma) = &row.lemma else { continue };
        lemma_rows += 1;
        // An identity row is written without the lemma column.
        assert_ne!(
            lemma, &row.key,
            "{}: identity row with a lemma column",
            row.key
        );
        assert!(
            keys.contains(lemma.as_str()),
            "{} -> {lemma}: not a noun",
            row.key
        );
    }
    // Most rows with a lemma come from the UD train pairs, so this floor is what
    // notices `extract_lexicons.py` overwriting the file: it writes `nouns.tsv`
    // from scratch and knows nothing about them. `scripts/extract_lexicons.py`
    // therefore re-applies them, and the count is the guard.
    assert!(
        lemma_rows >= 592,
        "only {lemma_rows} noun rows carry a lemma; \
         did something regenerate nouns.tsv without the UD pairs?"
    );
}

/// A `.curated.tsv` row must be a row of the lexicon it patches.
///
/// The patch is applied by `scripts/extract_lexicons.py`, but `build.rs` reads
/// only the finished `data/*.tsv`. A typo in a patch key would therefore be
/// invisible here and silently leave the generated row in place.
#[test]
fn curated_patches_describe_real_rows() {
    for name in [
        "nouns.tsv",
        "word_freq.tsv",
        "verbs.tsv",
        "informal_words.tsv",
        "informal_verbs.tsv",
    ] {
        let dir = format!("{}/data", env!("CARGO_MANIFEST_DIR"));
        let patch = format!("{dir}/{}", name.replace(".tsv", ".curated.tsv"));
        let Ok(text) = std::fs::read_to_string(&patch) else {
            continue;
        };
        // `word_freq.tsv` holds counts, not a u8 flag, so `rows()` would refuse it.
        let lexicon: HashSet<String> = std::fs::read_to_string(format!("{dir}/{name}"))
            .expect("lexicon file")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split('\t').next().unwrap_or("").to_string())
            .collect();
        for line in text
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let key = line.split('\t').next().expect("a patch line has a key");
            // A veto names a row the patch removes, so it need not be present;
            // anything else restores a row and must match one.
            let is_veto = line.ends_with("\t-");
            if is_veto {
                assert!(
                    !lexicon.contains(key),
                    "{patch}: vetoed key {key} is still present in {name}"
                );
            } else {
                assert!(
                    lexicon.contains(key),
                    "{patch}: {key} is not a row of {name}"
                );
            }
        }
    }
}

#[test]
fn informal_verbs_map_onto_formal_verbs_only() {
    let verbs = rows("verbs.tsv", &[3]);
    let formal: HashSet<&str> = verbs.iter().map(|row| row.key.as_str()).collect();
    let stems: HashSet<&str> = verbs
        .iter()
        .filter_map(|row| row.lemma.as_deref())
        .collect();
    for row in rows("informal_verbs.tsv", &[3]) {
        let target = row.lemma.as_deref().unwrap_or_default();
        assert!(
            formal.contains(target) || stems.contains(target),
            "{} -> {target}: target is not a formal verb",
            row.key
        );
        // A key that is already a formal verb gets rewritten into a different
        // verb (`شست` "washed" became `نشست` "sat"). `مون` is listed in
        // `verbs.tsv` only as the colloquial stem of `موندن`.
        assert!(
            !formal.contains(row.key.as_str()) || row.key == "مون",
            "{}: a formal verb is listed as informal",
            row.key
        );
    }
}

/// Every `informal_words.tsv` row must actually convert that way.
///
/// The lexicons are rule-heavy data with no gold sentences behind them, so a
/// rule that starts pre-empting a table row (`تونست` -> `تون است` instead of the
/// recorded `توانست`) went unnoticed. Holding out the table's own rows is the
/// cheapest gold this project owns.
#[test]
fn informal_words_convert_to_their_recorded_forms() {
    let pipeline = rishe::Pipeline::create(true, true, true);
    let mut checked = 0;
    for row in rows("informal_words.tsv", &[3]) {
        let want = row.lemma.as_deref().unwrap_or_default();
        let got = pipeline.process(&row.key).formal_text;
        assert_eq!(got, want, "{} converted to {got:?}", row.key);
        checked += 1;
    }
    assert!(checked >= 300, "only {checked} informal rows were checked");
}

/// A formal verb must survive `formalize` unchanged.
///
/// `formalize` runs on every token, so a rule with a stray stem turns real verbs
/// into phrases: `توانست` became `توان است`, `دانست` became `دان است`. Those
/// stems are nouns, so the lexicon check that guards the copula splitter could
/// not see it; the verb table can.
///
/// Only the verb table is asserted. `nouns.tsv` is a surface-frequency list that
/// also holds colloquial contractions (`ازت`, `بهش`), and turning those into
/// `از تو` / `به او` is the intended behaviour, so a noun-wide rule would need a
/// hand-written exemption list.
#[test]
fn formal_verbs_survive_formalize() {
    let pipeline = rishe::Pipeline::create(true, true, true);
    // `verbs.tsv` carries the colloquial stems too (`دوس`, `مون`, `رو`), and a
    // row the informal tables also list is meant to convert.
    let mut informal: HashSet<String> = rows("informal_verbs.tsv", &[3])
        .into_iter()
        .map(|row| row.key)
        .collect();
    informal.extend(
        rows("informal_words.tsv", &[3])
            .into_iter()
            .map(|row| row.key),
    );
    let mut rewritten = Vec::new();
    for row in rows("verbs.tsv", &[3]) {
        if informal.contains(&row.key) {
            continue;
        }
        let want = pipeline.normalize_with(&row.key, &[]).expect("normalize");
        let got = pipeline.process(&row.key).formal_text;
        if got != want {
            rewritten.push(format!("{} -> {got} (normalized: {want})", row.key));
        }
    }
    assert!(
        rewritten.is_empty(),
        "{} formal verbs were rewritten, first 20:\n{}",
        rewritten.len(),
        rewritten[..rewritten.len().min(20)].join("\n")
    );
}
