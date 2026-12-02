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
    // The broken plurals are the only rows with a lemma; losing them costs
    // 0.4 lemma points on UD and nothing else notices.
    assert!(
        lemma_rows >= 93,
        "only {lemma_rows} noun rows carry a lemma"
    );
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
