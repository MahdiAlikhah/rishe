#!/usr/bin/env python3
"""Derive lemma rows for `data/nouns.tsv` from the UD Persian train treebanks.

The lexicons are the ceiling on lemma accuracy, and these pairs cannot be guessed
from a suffix: `ساختاری` is an adjective, not `ساختار` + `ی`, while `فضای` is
`فضا` + ezafe. So the source is annotation, not a rule.

A pair is admitted only when both treebanks agree, on at least 80% of that
surface's occurrences in the *training* split, that its lemma is the same
non-identity word. The pinned test sets are never read here.

    python scripts/extract_lemma_pairs.py            # rewrite data/nouns.tsv
    python scripts/extract_lemma_pairs.py --check    # fail if it is out of date

Needs network the first time, then uses the cached `data/corpora/*-train.conllu`
(which is gitignored). UD is CC BY-SA 4.0; see NOTICE.md.
"""
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

CORPORA = Path(__file__).resolve().parents[1] / "data" / "corpora"
NOUNS = Path(__file__).resolve().parents[1] / "data" / "nouns.tsv"
UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Persian-{0}/r2.16/fa_{1}-ud-train.conllu"
TREEBANKS = (("Seraji", "seraji"), ("PerDT", "perdt"))

# Below this, one treebank is guessing and the row would encode noise.
AGREEMENT = 0.8


def canon(lemma):
    """The UD lemma convention `scripts/accuracy.py` scores against."""
    return lemma.replace("\u200c", "").split("#")[0]


def fetch(repo, name):
    """The training split, downloaded once (~600 MB total) into the cache.

    `data/corpora/` is gitignored, so a fresh clone has no copy. A network
    failure here must not reach the writer: truncating `nouns.tsv` to the Hazm
    rows would silently drop 499 lemma rows and only a test floor notices.
    """
    path = CORPORA / f"fa_{name}-ud-train.r2.16.conllu"
    if not path.exists():
        CORPORA.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name}", file=sys.stderr)
        try:
            urllib.request.urlretrieve(UD.format(repo, name), path)
        except OSError as error:
            sys.exit(f"cannot fetch {path.name}: {error}. "
                     f"`data/nouns.tsv` was left untouched.")
    return path.read_text(encoding="utf-8")


def by_surface(conllu):
    tally = defaultdict(Counter)
    for block in conllu.split("\n\n"):
        for line in block.splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 4 or "-" in cols[0] or "." in cols[0]:
                continue
            if cols[2] not in ("_", ""):
                tally[cols[1]][canon(cols[2])] += 1
    return tally


def pairs():
    """Surface -> lemma, where both treebanks agree."""
    tallies = [by_surface(fetch(*tb)) for tb in TREEBANKS]
    out = {}
    for surface in set(tallies[0]) & set(tallies[1]):
        votes = []
        for tally in tallies:
            counts = tally[surface]
            total = sum(counts.values())
            lemma, n = counts.most_common(1)[0]
            votes.append((lemma, n / total))
        (left, lp), (right, rp) = votes
        if left == right and left != surface and lp >= AGREEMENT and rp >= AGREEMENT:
            out[surface] = left
    return out


def is_key(word):
    """Whether `word` can be a `nouns.tsv` key, per the checks in `build.rs`.

    `build.rs` refuses whitespace and an edge ZWNJ (that ZWNJ is stripped by
    normalization, so the key can never match) and any non-Persian character.
    UD train does contain edge-ZWNJ surfaces (`خسته‌`); they are dropped here.
    """
    if not word or word.startswith("\u200c") or word.endswith("\u200c"):
        return False
    return all(ch == "\u200c" or "\u0600" <= ch <= "\u06ff" for ch in word)


def read_rows(path: Path | None = None):
    return [line for line in (path or NOUNS).read_text(encoding="utf-8").splitlines() if line]


def render(existing):
    """The curated pairs that can be written as a `nouns.tsv` lemma row.

    A surface that is not already a key is refused even when its lemma is: a new
    key makes `is_known_noun` true, and `stem`/`split_token` return the whole
    token for a known noun before their suffix rules run. So a row for
    `بزرگترین` hides the `ترین` boundary (`["بزرگ", "ترین"]` becomes the whole
    token) and a row for `مردگان` hides the `گان` restore (`مرده` becomes
    `مردگان`) — for no lemma gain, since the suffix rule already produced the
    right lemma. `tests::a_preverb_does_not_cut_a_verb_a_suffix_or_a_superlative`
    and `tests::verb_forms_do_not_stem_to_a_prefix_plus_a_clitic` hold that.

    An existing curated row wins: the broken-plural list was reviewed by hand and
    `noun_lemmas_are_nouns` treats it as data, so a disagreement is reported
    rather than silently overwritten.
    """
    keys = {line.split("\t", 1)[0] for line in existing}
    curated = {line.split("\t", 1)[0]: line.split("\t")[1]
               for line in existing if line.count("\t") == 2}
    added = {}
    already = 0
    skipped_new_key = 0
    for surface, lemma in pairs().items():
        if not is_key(surface):
            continue
        if lemma not in keys:
            continue  # cannot be written without violating noun_lemmas_are_nouns
        if surface in curated:
            already += 1
            continue
        if surface not in keys:
            skipped_new_key += 1
            continue  # see the docstring: this row would shadow a suffix rule
        added[surface] = lemma
    return curated, added, already, skipped_new_key


def main(argv, nouns: Path | None = None):
    nouns = nouns or NOUNS
    check = "--check" in argv
    existing = read_rows(nouns)
    curated, added, already, skipped = render(existing)

    if check:
        present = set(existing)
        stale = [f"{s}\t{l}\t1" for s, l in sorted(added.items())
                 if f"{s}\t{l}\t1" not in present]
        if stale:
            print(f"nouns.tsv is out of date: {len(stale)} rows missing, "
                  f"first 10: {stale[:10]}", file=sys.stderr)
            return 1
        print(f"lemma rows: {len(curated)} curated + {len(added)} extracted, up to date")
        return 0

    # Merge: every extracted row replaces/inserts at its sorted position.
    rows = {}
    for line in existing:
        rows[line.split("\t", 1)[0]] = line
    for surface, lemma in added.items():
        rows[surface] = f"{surface}\t{lemma}\t1"
    ordered = sorted(rows.values(), key=lambda line: line.split("\t", 1)[0].encode("utf-8"))
    nouns.write_text("\n".join(ordered) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(ordered):,} rows to {nouns.name}: "
          f"{len(curated)} curated lemma rows, {len(added)} added, {already} already curated, "
          f"{skipped} refused because the surface is not a key yet")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
