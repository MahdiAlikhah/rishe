#!/usr/bin/env python3
"""
Downloads Hazm's raw lexicons, merges Parsivar broken plurals (Mokassar) and colloquial
mappings, normalizes everything to canonical Persian, and writes `data/*.tsv` for `build.rs`.
"""

from pathlib import Path
import shutil
import sys
import urllib.request

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

HAZM_WORDS_URL = "https://raw.githubusercontent.com/roshan-research/hazm/master/hazm/data/words.dat"
HAZM_VERBS_URL = "https://raw.githubusercontent.com/roshan-research/hazm/master/hazm/data/verbs.dat"
HAZM_INFORMAL_URL = (
    "https://raw.githubusercontent.com/roshan-research/hazm/master/hazm/data/iwords.dat"
)
POS_NOUN  = 1 << 0  # 0x01
POS_ADJ   = 1 << 1  # 0x02
POS_PROPN = 1 << 2  # 0x04
POS_PRON  = 1 << 3  # 0x08
POS_ADV   = 1 << 4  # 0x10
POS_NUM   = 1 << 5  # 0x20


def canonical_persian(text: str) -> str:
    text = text.strip()
    replacements = {
        "\u064a": "\u06cc",  # Arabic Yeh -> Persian Yeh (ی)
        "\u0649": "\u06cc",  # Alef Maksura -> Persian Yeh (ی)
        "\u0643": "\u06a9",  # Arabic Kaf -> Persian Keh (ک)
        "\u06c0": "\u0647",  # Heh with Yeh -> Heh (ه)
        "\u0629": "\u0647",  # Teh Marbuta -> Heh (ه); `normalize` maps it too
        "\u0640": "",        # Strip Tatweel
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return "".join(
        ch for ch in text if not (0x064B <= ord(ch) <= 0x0652 or ord(ch) == 0x0670)
    )


def is_token_key(word: str) -> bool:
    """Whether `word` can ever come back from the tokenizer as a single token.

    Mirrors the assertions in `build.rs`, which refuses the row outright: no
    whitespace (the tokenizer splits on it), no ZWNJ at either edge (the
    normalizer strips it, so the key can never match) and Persian letters or ZWNJ
    only. 16k of the old `nouns.tsv` rows were like that.
    """
    if not word or word != word.strip() or "\u200c" in (word[:1] + word[-1:]):
        return False
    for ch in word:
        if ch == "\u200c":
            continue
        if not "\u0600" <= ch <= "\u06ff":
            return False
    return True


# A plural is not a base noun — the splitter already reduces `کتابها` to `کتاب`,
# and a row for the plural makes `stem`/`split_token` return the whole token.
#
# Which plurals to drop cannot be decided from spelling: the committed file keeps
# `تنها`, `زنها` and `آنها` while removing `آخوندها`, and every candidate rule
# (`ها` suffix, short stem, stem is a key) also hits real words. Those decisions
# are recorded in the `.curated.tsv` next to each lexicon instead.


def is_verb_key(stem: str, lemma: str) -> bool:
    """Whether a `verbs.tsv` row is one `build.rs` accepts.

    A verb lemma is a past stem, so it cannot end in `ن`: that is the
    infinitive, and `conjugate` would build `تبیدنم` from it. `build.rs` asserts
    this too, so a raw row like `تب#تبیدن` has to be dropped here.
    """
    return is_token_key(stem) and lemma and not lemma.endswith("ن")


def parse_pos_flags(raw_pos_str: str) -> int:
    flags = 0
    for tag in raw_pos_str.replace(";", ",").split(","):
        t = tag.strip().upper()
        if t == "N":
            flags |= POS_NOUN
        elif t in ("AJ", "ADJ"):
            flags |= POS_ADJ
        elif t in ("NE", "PROPN", "NP"):
            flags |= POS_PROPN | POS_NOUN
        elif t in ("PRO", "PRON"):
            flags |= POS_PRON
        elif t == "ADV":
            flags |= POS_ADV
        elif t == "NUM":
            flags |= POS_NUM
    return flags if flags > 0 else POS_NOUN


def download_if_missing(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"Downloading {url} -> {dest}...")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            print(
                f"  [warn] Could not download {url} ({e}). Proceeding with built-in lexicon."
            )
    return dest


def carried_flags(out_path: Path) -> dict[str, int]:
    """The POS flags already in `out_path`, keyed by word.

    Flags cannot be derived from Hazm's raw POS column. `آتشین` and `اجاره` have
    the same raw variants (`N,AJ` then `0`), yet the committed file gives one
    flag `1` and the other `3`; `آداب` is `N,AJ,RES,PL` upstream but `1` in the
    file. So the column was curated by hand, and the only way to reproduce it is
    to carry it forward from the file being rewritten. A key the file has never
    seen falls back to `parse_pos_flags`, which is a guess.
    """
    carried: dict[str, int] = {}
    if not out_path.exists():
        return carried
    for line in out_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[-1].isdigit():
            carried[parts[0]] = int(parts[-1])
    return carried


def build_nouns_tsv(raw_words_path: Path, out_path: Path):
    carried = carried_flags(out_path)
    word_map: dict[str, tuple[str, int]] = {}

    with open(raw_words_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if not parts:
                continue
            word = canonical_persian(parts[0])
            if not word:
                continue
            # A key the tokenizer can never produce is dead weight in the
            # compiled FST, so it is dropped at generation time too.
            if not is_token_key(word):
                continue
            raw_pos = parts[2] if len(parts) >= 3 else "N"
            flags = parse_pos_flags(raw_pos)
            # Several raw spellings canonicalize to one key (`اجاره` and `اجارة`
            # are both `اجاره`). The flags are curated rather than derived — see
            # `carried_flags` — so this only picks the fallback for a key the
            # committed file has never seen.
            word_map.setdefault(word, (word, flags))

    mokassar_mappings = {
        "کتب": "کتاب",
        "مدارس": "مدرسه",
        "مساجد": "مسجد",
        "منازل": "منزل",
        "مراکز": "مرکز",
        "منابع": "منبع",
        "موارد": "مورد",
        "مسائل": "مسئله",
        "شرایط": "شرط",
        "حقایق": "حقیقت",
        "دقایق": "دقیقه",
        "وقایع": "واقعه",
        "عوامل": "عامل",
        "قوانین": "قانون",
        "فرشتگان": "فرشته",
        "علما": "عالم",
        "شهدا": "شهید",
        "فقرا": "فقیر",
        "امرا": "امیر",
        "وزرا": "وزیر",
        "وکلا": "وکیل",
        "اطبا": "طبیب",
        "ادبا": "ادیب",
        "شعرا": "شاعر",
        "عرفا": "عارف",
        "عقلا": "عاقل",
        "غربا": "غریب",
        "افراد": "فرد",
        "اعضا": "عضو",
        "اجزا": "جزء",
        "اشیا": "شیء",
        "اسامی": "اسم",
        "اراضی": "ارض",
        "اهالی": "اهل",
        "اماکن": "مکان",
        "اوقات": "وقت",
        "اعمال": "عمل",
        "افعال": "فعل",
        "اقلام": "قلم",
        "اموال": "مال",
        "احوال": "حال",
        "اشکال": "شکل",
        "انواع": "نوع",
        "ابزار": "ابزار",
        "اسناد": "سند",
        "اشخاص": "شخص",
        "اهداف": "هدف",
        "امواج": "موج",
        "ارواح": "روح",
        "اجسام": "جسم",
        "ابعاد": "بعد",
        "اعداد": "عدد",
        "اقسام": "قسم",
        "احکام": "حکم",
        "افکار": "فکر",
        "اخبار": "خبر",
        "آثار": "اثر",
        "آداب": "ادب",
        "آیات": "آیه",
        "دفاتر": "دفتر",
        "مقاصد": "مقصد",
        "مظاهر": "مظهر",
        "مناظر": "منظره",
        "مباحث": "مبحث",
        "مفاهیم": "مفهوم",
        "مضامین": "مضمون",
        "مشاهیر": "مشهور",
        "تصاویر": "تصویر",
        "قوانین": "قانون",
        "تکالیف": "تکلیف",
        "تدابیر": "تدبیر",
        "تفاسیر": "تفسیر",
        "تغییرات": "تغییر",
        "روابط": "رابطه",
        "ضوابط": "ضابطه",
        "عواطف": "عاطفه",
        "عواقب": "عاقبت",
        "فواصل": "فاصله",
        "قواعد": "قاعده",
        "موانع": "مانع",
        "منافع": "منفعت",
        "جوامع": "جامعه",
        "سواحل": "ساحل",
        "عجایب": "عجیبه",
        "غرایب": "غریبه",
        "مصائب": "مصیبت",
        "جرایم": "جرم",
        "ضمایم": "ضمیمه",
        "علایم": "علامت",
        "غنایم": "غنیمت",
        "رسایل": "رساله",
        "وسایل": "وسیله",
        "فضایل": "فضیلت",
        "قبایل": "قبیله",
        "دلایل": "دلیل",
        "مسائل": "مسئله",
    }

    for plural, singular in mokassar_mappings.items():
        p_norm = canonical_persian(plural)
        s_norm = canonical_persian(singular)
        # The plural maps to its singular; only the singular becomes a base key,
        # and the plural itself does not (see `is_plural_key`).
        if is_token_key(s_norm):
            word_map.setdefault(s_norm, (s_norm, POS_NOUN))
        word_map[p_norm] = (s_norm, POS_NOUN)

    # The curated flags win over the guess, for every key that has one.
    word_map = {
        word: (lemma, carried.get(word, flags))
        for word, (lemma, flags) in word_map.items()
    }

    sorted_items = sorted(word_map.items(), key=lambda kv: kv[0].encode("utf-8"))
    with open(out_path, "w", encoding="utf-8") as out:
        for word, (lemma, flags) in sorted_items:
            # An identity row needs no lemma column; build.rs reads `key<TAB>flags`.
            if lemma == word:
                out.write(f"{word}\t{flags}\n")
            else:
                out.write(f"{word}\t{lemma}\t{flags}\n")
    print(f"Wrote {len(sorted_items):,} nouns/mokassar entries to {out_path}")


def build_word_freq_tsv(raw_words_path: Path, out_path: Path):
    freq: dict[str, int] = {}
    with open(raw_words_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            word = canonical_persian(parts[0])
            if not word or any(ch.isspace() for ch in word):
                continue
            try:
                count = int(parts[1])
            except ValueError:
                continue
            # A zero count is a placeholder row, not a frequency. Keeping those
            # made `spell_correct` prefer junk over real words.
            if count <= 0 or not is_token_key(word):
                continue
            if count > freq.get(word, -1):
                freq[word] = count

    with open(out_path, "w", encoding="utf-8") as out:
        for word in sorted(freq):
            out.write(f"{word}\t{freq[word]}\n")
    print(f"Wrote {len(freq):,} word frequencies to {out_path}")


# Hazm's `verbs.dat` is wrong for these rows and the committed file was corrected
# by hand (see the 1.1.0 CHANGELOG). They are listed rather than derived so a
# regeneration reproduces the correction instead of undoing it.
VERB_ROWS_TO_DROP = {
    # `X#X` rows whose lemma is the infinitive: `build.rs` rejects a past stem
    # ending in `ن`.
    "آسغدن", "آلیختن", "آلیزیدن", "آهاردن", "بیختن", "تنیدن", "داویدن",
    "شخودن", "نیازیدن", "پیچاندن", "پیچیدن",
    # A present stem read off the wrong verb: `شنفت` is "heard", not `شنیدن`.
    "شنفت", "گدشت", "یابید",
}
# Hazm lists the infinitive where the past stem belongs; `conjugate` built
# `تبیدنم` from the un-fixed row.
VERB_LEMMA_FIXES = {
    "تب": "تبید",
    "تبیدن": "تبید",
    "داویدن": "داوید",
    "شنو": "شنید",
    "گذر": "گذشت",
    "یاب": "یافت",
}


def apply_verb_hand_fixes(rows: dict[str, str]) -> dict[str, str]:
    """Correct or drop the rows Hazm gets wrong, before the priority table."""
    return {
        stem: VERB_LEMMA_FIXES.get(stem, lemma)
        for stem, lemma in rows.items()
        if stem not in VERB_ROWS_TO_DROP
    }


def build_verbs_tsv(raw_verbs_path: Path, out_path: Path):
    stem_to_lemma: dict[str, str] = {}

    with open(raw_verbs_path, encoding="utf-8") as f:
        for line in f:
            line = canonical_persian(line)
            if not line or line.startswith("#") or "#" not in line:
                continue
            parts = line.split("#")
            past_stem = parts[0].strip()
            present_stem = parts[1].strip()
            if not past_stem:
                continue
            # UD-Seraji / UD-PerDT / Hazm standard: canonical verb lemma is the past_stem
            if is_verb_key(past_stem, past_stem):
                stem_to_lemma[past_stem] = past_stem
            if present_stem and is_verb_key(present_stem, past_stem):
                # Only set present_stem if not already claimed by a past_stem
                stem_to_lemma.setdefault(present_stem, past_stem)

    # Priority overrides for high-frequency Persian verbs whose present stems
    # collide with rare past stems (e.g., کن -> کرد instead of کند)
    priority_stems = {
        "است": "بود",
        "هست": "بود",
        "نیست": "بود",
        "بود": "بود",
        "باش": "بود",
        "کن": "کرد",
        "کرد": "کرد",
        "شو": "شد",
        "شد": "شد",
        "ده": "داد",
        "داد": "داد",
        "رو": "رفت",
        "رفت": "رفت",
        "خواه": "خواست",
        "خواست": "خواست",
        "دار": "داشت",
        "داشت": "داشت",
        "گو": "گفت",
        "گوی": "گفت",
        "گفت": "گفت",
        "آ": "آمد",
        "آی": "آمد",
        "آمد": "آمد",
        "بر": "برد",
        "برد": "برد",
        "زن": "زد",
        "زد": "زد",
        "گیر": "گرفت",
        "گرفت": "گرفت",
        "بین": "دید",
        "دید": "دید",
        "دان": "دانست",
        "دانست": "دانست",
        "توان": "توانست",
        "توانست": "توانست",
    }
    stem_to_lemma.update(priority_stems)
    stem_to_lemma = apply_verb_hand_fixes(stem_to_lemma)

    sorted_items = sorted(
        stem_to_lemma.items(), key=lambda kv: kv[0].encode("utf-8")
    )
    with open(out_path, "w", encoding="utf-8") as out:
        for stem, lemma in sorted_items:
            out.write(f"{stem}\t{lemma}\t128\n")
    print(
        f"Wrote {len(sorted_items):,} verb stems (UD past-stem format) to {out_path}"
    )


# `iwords.dat` rows the committed file corrected by hand (see the 1.1.0
# CHANGELOG). Listed, not derived, so a regeneration reproduces the correction.
INFORMAL_ROWS_TO_DROP = {
    # Real formal words: rewriting them changed how ordinary text lemmatizes.
    "آنرا", "اونم", "اینکار", "بازم", "سیا", "کا", "رو", "اینه",
    # Misspellings Hazm maps to an invented target.
    "بولیزشلواری", "ماکروفر",
}
INFORMAL_LEMMA_FIXES = {
    "ایشالا": "انشاءالله",
    "چکار": "چه\u200cکار",
    "انقدری": "آن\u200cقدری",
    "اونقدری": "آن\u200cقدری",
    "همینجا": "همین\u200cجا",
}
# Rows the frequency filter would drop but the committed file keeps: ordinary
# spellings the corpus is too small to vouch for.
INFORMAL_ROWS_TO_KEEP = {
    "اموزشگاه": "آموزشگاه",
    "اومده": "آمده",
    "خانوما": "خانم\u200cها",
    "مهمون": "مهمان",
    "مهمونا": "مهمان\u200cها",
    "چشا": "چشم\u200cها",
}


def build_informal_tsvs(
    raw_informal_path: Path, words_out: Path, verbs_out: Path, raw_words_path: Path
):
    informal_map: dict[str, str] = {
        "اون": "آن",
        "اونا": "آن\u200cها",
        "اینا": "این\u200cها",
        "همون": "همان",
        "واسه": "برای",
        "اگه": "اگر",
        "مگه": "مگر",
        "دیگه": "دیگر",
        "کدوم": "کدام",
        "چیه": "چیست",
        "کیه": "کیست",
        "داره": "دارد",
        "دارن": "دارند",
        "دارین": "دارید",
        "نیستش": "نیست",
        "هستش": "هست",
        "میشه": "می\u200cشود",
        "نمیشه": "نمی\u200cشود",
        "میخوام": "می\u200cخواهم",
        "می\u200cخوام": "می\u200cخواهم",
        "میخوای": "می\u200cخواهی",
        "میخواد": "می\u200cخواهد",
        "میخوان": "می\u200cخواهند",
    }

    if raw_informal_path.exists():
        with open(raw_informal_path, encoding="utf-8") as f:
            for line in f:
                line = canonical_persian(line)
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2 and is_token_key(parts[0]) and is_token_key(parts[1]):
                    informal_map[parts[0]] = parts[1]

    # Informal forms are looked up before the noun lexicon, so drop keys that are
    # real, common words (تو, خان, رو): corpus freq within 8x of the target's.
    freq: dict[str, int] = {}
    with open(raw_words_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("	")
            if len(parts) >= 2 and parts[1].isdigit():
                w = canonical_persian(parts[0])
                freq[w] = max(freq.get(w, 0), int(parts[1]))
    informal_map = {
        k: v
        for k, v in informal_map.items()
        if freq.get(k, 0) * 8 < freq.get(v, 0) or freq.get(k, 0) == 0
    }
    # Hand corrections, applied last so they win over the frequency filter too.
    informal_map.update(INFORMAL_ROWS_TO_KEEP)
    informal_map = {
        k: INFORMAL_LEMMA_FIXES.get(k, v)
        for k, v in informal_map.items()
        if k not in INFORMAL_ROWS_TO_DROP
    }

    sorted_words = sorted(informal_map.items(), key=lambda kv: kv[0].encode("utf-8"))
    with open(words_out, "w", encoding="utf-8") as out:
        for inf, form in sorted_words:
            out.write(f"{inf}\t{form}\t1\n")

    informal_verb_stems = {
        "گ": "گوی",
        "د": "ده",
        "ر": "رو",
        "خوا": "خواه",
        "ذار": "گذار",
        "ذشت": "گذشت",
        "شین": "نشین",
        # `شست` is not here: it is the formal verb "washed", and mapping it to
        # `نشست` ("sat") shipped a wrong rewrite of a real word.
        "تون": "توان",
        "دون": "دان",
        "خون": "خوان",
        "مون": "مان",
    }
    sorted_verbs = sorted(informal_verb_stems.items(), key=lambda kv: kv[0].encode("utf-8"))
    with open(verbs_out, "w", encoding="utf-8") as out:
        for inf_stem, form_stem in sorted_verbs:
            out.write(f"{inf_stem}\t{form_stem}\t128\n")

    print(f"Wrote {len(sorted_words):,} informal words and {len(sorted_verbs):,} informal verb stems.")


def regenerate(data_dir: Path, raw_dir: Path | None = None) -> dict[str, Path]:
    """Write every lexicon into `data_dir` and return where each landed.

    `raw_dir` is where the downloaded Hazm files live; `--check` keeps them out
    of `data/` so a verification run does not leave new files behind.
    """
    raw_dir = raw_dir or data_dir
    raw_words = download_if_missing(HAZM_WORDS_URL, raw_dir / "raw_hazm_words.dat")
    raw_verbs = download_if_missing(HAZM_VERBS_URL, raw_dir / "raw_hazm_verbs.dat")
    raw_inf = download_if_missing(HAZM_INFORMAL_URL, raw_dir / "raw_hazm_informal.dat")

    build_nouns_tsv(raw_words, data_dir / "nouns.tsv")
    build_word_freq_tsv(raw_words, data_dir / "word_freq.tsv")
    build_verbs_tsv(raw_verbs, data_dir / "verbs.tsv")
    build_informal_tsvs(raw_inf, data_dir / "informal_words.tsv",
                        data_dir / "informal_verbs.tsv", raw_words)
    return {name: data_dir / name for name in FILES}


FILES = ["nouns.tsv", "word_freq.tsv", "verbs.tsv",
         "informal_words.tsv", "informal_verbs.tsv"]


# Every lexicon is generated, then patched by `<name>.curated.tsv`, which holds the
# rows that come from judgement rather than from Hazm. Without this split the
# generator cannot reproduce `data/` at all: which of `زنها` and `آخوندها` counts
# as a base noun, whether `ست` is the copula, and which `verbs.dat` rows are wrong
# are all decisions no rule recovers — and each attempt at one also deleted real
# words (`آب‌بها`, `تنها`).
#
# The patch format is deliberately the same TSV, so it reads like the file it
# fixes:
#
#   <key>\t<lemma>\t<flags>   replace or add that row
#   <key>\t-                 drop that key from the generated file
FILES = ["nouns.tsv", "word_freq.tsv", "verbs.tsv",
         "informal_words.tsv", "informal_verbs.tsv"]


def patch_path(data_dir: Path, name: str) -> Path:
    return data_dir / name.replace(".tsv", ".curated.tsv")


def apply_patch(rows: dict[str, str], patch: Path) -> dict[str, str]:
    """Apply one `.curated.tsv` to the generated rows."""
    for key, line in read_patch(patch):
        if line is None:
            rows.pop(key, None)
        else:
            rows[key] = line
    return rows


def read_patch(patch: Path) -> list[tuple[str, str | None]]:
    """The patch as `(key, row)` pairs, with `row is None` for a veto."""
    if not patch.exists():
        return []
    out = []
    for line in patch.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        out.append((parts[0], None if len(parts) == 2 and parts[1] == "-" else line))
    return out


def write_rows(path: Path, rows: dict[str, str]) -> None:
    ordered = sorted(rows.values(), key=lambda line: line.split("\t", 1)[0].encode("utf-8"))
    path.write_text("\n".join(ordered) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(ordered):,} rows to {path}")


def check(data_dir: Path) -> int:
    """Regenerate (plus the curated patch and the UD pairs) and diff.

    This is the gate the script never had: without it, a change to
    `canonical_persian` or to `build.rs` leaves `data/` stale and nothing notices
    until someone re-runs the generator by hand and reviews a 1,000-row diff.
    """
    scratch = data_dir / "regenerated"
    # `data/regenerated/` must not ship: it is a scratch copy, and `cargo package`
    # picks up anything under `data/`.
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / ".gitignore").write_text("*\n", encoding="utf-8")
    for name in FILES:
        shutil.copy(data_dir / name, scratch / name)

    # Reuse the committed downloads; never fetch into `data/` from a check run.
    regenerate(scratch, raw_dir=data_dir)
    # The pipeline ends with the UD lemma rows, so a check that skips them would
    # report all 499 as missing.
    from extract_lemma_pairs import main as extract_lemma_pairs
    extract_lemma_pairs([], nouns=scratch / "nouns.tsv")
    # The patch goes last: it can veto a row either earlier stage produced.
    for name in FILES:
        patch_rows(scratch, name, patch_dir=data_dir)

    stale = []
    for name in FILES:
        old = {l.split("\t", 1)[0]: l for l in (data_dir / name).read_text(encoding="utf-8").splitlines()}
        new = {l.split("\t", 1)[0]: l for l in (scratch / name).read_text(encoding="utf-8").splitlines()}
        # A veto removes a row, so it is not staleness: the expected set is the
        # generated rows minus the ones the patch deliberately drops.
        vetoed = {key for key, line in read_patch(patch_path(data_dir, name)) if line is None}
        missing = sorted(set(old) - set(new) - vetoed)
        added = sorted(set(new) - set(old))
        differing = sorted(k for k in set(old) & set(new) if old[k] != new[k])
        if added or missing or differing:
            stale.append(f"{name}: {len(added)} added, {len(missing)} lost, "
                         f"{len(differing)} changed; first: "
                         f"{(added + missing + differing)[:3]}")
    if stale:
        print("data/ is out of date:\n  " + "\n  ".join(stale), file=sys.stderr)
        return 1
    print(f"data/: {len(FILES)} lexicons up to date")
    return 0


def apply_patch_rows(data_dir: Path, name: str):
    """The patch as `(key, row)` pairs, with `row is None` for a veto."""
    patch = patch_path(data_dir, name)
    if not patch.exists():
        return []
    out = []
    for line in patch.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        out.append((parts[0], None if len(parts) == 2 and parts[1] == "-" else line))
    return out


def patch_rows(data_dir: Path, name: str, patch_dir: Path | None = None) -> None:
    """Apply `<name>.curated.tsv` to `<name>` in place.

    `patch_dir` is where the patch lives when the rows being fixed are a scratch
    copy: `--check` regenerates elsewhere but must read the committed patches.
    """
    path = data_dir / name
    rows = {r.split("\t", 1)[0]: r for r in path.read_text(encoding="utf-8").splitlines() if r}
    write_rows(path, apply_patch(rows, patch_path(patch_dir or data_dir, name)))


if __name__ == "__main__":
    if "--check" in sys.argv:
        raise SystemExit(check(DATA_DIR))

    regenerate(DATA_DIR)

    # `build_nouns_tsv` writes the file from scratch, so the UD lemma rows have to
    # be re-applied or this command silently drops them.
    print("\nRe-applying the UD train lemma pairs...")
    from extract_lemma_pairs import main as extract_lemma_pairs
    extract_lemma_pairs([])

    # Last, so a veto can remove a row either earlier stage produced.
    for name in FILES:
        patch_rows(DATA_DIR, name)