use fst::MapBuilder;
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter};
use std::path::Path;

const FLAG_IDENTITY: u64 = 1 << 55;
const DEFAULT_VERB_FLAG: u8 = 1 << 7; // 0x80: Verb stem

struct StringTableBuilder {
    blob: Vec<u8>,
    cache: HashMap<String, (u64, u64)>,
}

impl StringTableBuilder {
    fn new() -> Self {
        Self {
            blob: Vec::with_capacity(256 * 1024),
            cache: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> (u64, u64) {
        if let Some(&(offset, len)) = self.cache.get(s) {
            return (offset, len);
        }
        let offset = self.blob.len() as u64;
        let len = s.len() as u64;
        self.blob.extend_from_slice(s.as_bytes());
        self.cache.insert(s.to_owned(), (offset, len));
        (offset, len)
    }
}

fn main() {
    println!("cargo:rerun-if-changed=data/nouns.tsv");
    println!("cargo:rerun-if-changed=data/verbs.tsv");
    println!("cargo:rerun-if-changed=data/informal_words.tsv");
    println!("cargo:rerun-if-changed=data/informal_verbs.tsv");
    println!("cargo:rerun-if-changed=data/word_freq.tsv");
    println!("cargo:rerun-if-changed=data/offensive_words.txt");

    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR not set");
    let out_path = Path::new(&out_dir);

    let mut string_table = StringTableBuilder::new();

    compile_tsv_to_fst(
        Path::new("data/nouns.tsv"),
        &out_path.join("nouns.fst"),
        &mut string_table,
        true,
    );

    compile_tsv_to_fst(
        Path::new("data/verbs.tsv"),
        &out_path.join("verbs.fst"),
        &mut string_table,
        false,
    );

    compile_tsv_to_fst(
        Path::new("data/informal_words.tsv"),
        &out_path.join("informal_words.fst"),
        &mut string_table,
        false,
    );

    compile_tsv_to_fst(
        Path::new("data/informal_verbs.tsv"),
        &out_path.join("informal_verbs.fst"),
        &mut string_table,
        false,
    );

    let blob_path = out_path.join("lemmas_blob.bin");
    fs::write(&blob_path, &string_table.blob).expect("Failed to write lemmas_blob.bin");

    compile_freq_fst(
        Path::new("data/word_freq.tsv"),
        &out_path.join("word_freq.fst"),
    );
}

fn read_lines(tsv_path: &Path) -> impl Iterator<Item = String> {
    let file = File::open(tsv_path).unwrap_or_else(|e| {
        panic!(
            "cannot open {}: {e} (data/ must ship with the crate)",
            tsv_path.display()
        )
    });
    BufReader::new(file)
        .lines()
        .map(|line| line.expect("Invalid UTF-8 in TSV"))
}

fn write_fst(fst_out_path: &Path, entries: BTreeMap<String, u64>) {
    let wtr = BufWriter::new(File::create(fst_out_path).expect("Failed to create FST file"));
    let mut builder = MapBuilder::new(wtr).expect("Failed to init MapBuilder");
    for (key, value) in entries {
        builder
            .insert(key.as_bytes(), value)
            .expect("FST insert failed");
    }
    builder.finish().expect("Failed to finish FST");
}

fn compile_freq_fst(tsv_path: &Path, fst_out_path: &Path) {
    let mut entries: BTreeMap<String, u64> = BTreeMap::new();

    for line in read_lines(tsv_path) {
        let mut parts = line.trim().split('\t');
        let key = parts.next().unwrap_or("");
        if key.is_empty() {
            continue;
        }
        let freq = parts
            .next()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        entries.insert(key.to_owned(), freq);
    }

    write_fst(fst_out_path, entries);
}

fn compile_tsv_to_fst(
    tsv_path: &Path,
    fst_out_path: &Path,
    string_table: &mut StringTableBuilder,
    use_identity_sentinel: bool,
) {
    let mut entries: BTreeMap<String, u64> = BTreeMap::new();

    for line in read_lines(tsv_path) {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split('\t').map(|s| s.trim()).collect();
        let key = parts[0];
        // `nouns.tsv` writes an identity row as `key<TAB>flags`; only a row whose
        // lemma differs (`کتب` -> `کتاب`) carries the lemma column.
        let (lemma, flags) = if use_identity_sentinel && parts.len() == 2 {
            (key, parts.get(1))
        } else {
            (parts.get(1).copied().unwrap_or(key), parts.get(2))
        };
        let pos_flags: u8 =
            flags
                .and_then(|s| s.parse().ok())
                .unwrap_or(if use_identity_sentinel {
                    1
                } else {
                    DEFAULT_VERB_FLAG
                });

        if key.is_empty() {
            continue;
        }

        // A key with whitespace can never come back from the tokenizer, so it is
        // dead weight in the FST. The check is here rather than only in the
        // generator because a hand-edited TSV would otherwise slip through
        // (e.g. a present stem like `آهنج یا آهاز`).
        assert!(
            !key.chars().any(char::is_whitespace),
            "{}: key {key:?} contains whitespace and can never be a token",
            tsv_path.display()
        );
        // A ZWNJ at either edge is stripped by normalization, so such a key is
        // unreachable too: `آسوده‌` would never match, and `آسوده` is already in the
        // file.
        assert!(
            !key.starts_with('\u{200C}') && !key.ends_with('\u{200C}'),
            "{}: key {key:?} has an edge ZWNJ and can never be a token",
            tsv_path.display()
        );
        // A key must be Persian letters and ZWNJ only. `مشبهñبه` (a Latin ñ) and
        // `گله‌دار8602` (digits glued on by a bad merge) tokenize to themselves,
        // so they could only ever match that exact junk spelling.
        assert!(
            key.chars()
                .all(|ch| ch == '\u{200C}' || ('\u{0600}'..='\u{06FF}').contains(&ch)),
            "{}: key {key:?} has a character outside Persian letters and ZWNJ",
            tsv_path.display()
        );
        // A verb lemma is a past stem, so it cannot end in `ن`: that is the
        // infinitive. `تب`/`نیاز` shipped with `تبیدن`/`نیازیدن` as the lemma, and
        // because the lemma becomes the past stem, `conjugate` built `تبیدنم`
        // instead of `تبیدم` from them.
        assert!(
            !(tsv_path.ends_with("verbs.tsv") && lemma.trim_end().ends_with('ن')),
            "{}: key {key:?} has the infinitive {lemma:?} as its past stem",
            tsv_path.display()
        );

        let packed_val: u64 = if use_identity_sentinel && key == lemma {
            ((pos_flags as u64) << 56) | FLAG_IDENTITY
        } else {
            let (offset, len) = string_table.intern(lemma);
            ((pos_flags as u64) << 56) | ((offset & 0x7FFF_FFFF) << 24) | (len & 0x00FF_FFFF)
        };

        entries.insert(key.to_owned(), packed_val);
    }

    write_fst(fst_out_path, entries);
}
