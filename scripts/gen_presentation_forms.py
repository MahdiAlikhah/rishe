import os
import pathlib
import re
import unicodedata

# The generator wrote to one machine's absolute path, so it could not be re-run
# anywhere else. Resolve the crate root from this file instead.
_root = pathlib.Path(__file__).resolve().parent.parent

ranges = [(0xFB50, 0xFE00), (0xFE70, 0xFF00)]
final = {"\u0643": "\u06A9", "\u064A": "\u0649", "\u06C0": "\u0647"}

entries = []
for lo, hi in ranges:
    for cp in range(lo, hi):
        ch = chr(cp)
        if unicodedata.category(ch)[0] != "L":
            continue
        norm = unicodedata.normalize("NFKC", ch)
        if norm == ch:
            continue
        # The isolated harakat (`FE70`-`FE7F`) decompose to a space or a tatweel
        # plus a combining mark: `ﹰ` is " ً" and `ﹱ` is "ـً". Neither the space
        # nor the tatweel is part of the character, so keep only the mark,
        # otherwise the whole block was skipped by the letter filter below and
        # `strip_diacritics` never saw an isolated-form haraka.
        marks = [c for c in norm if unicodedata.category(c) == "Mn"]
        if marks and all(c in " \u0640" or unicodedata.category(c) == "Mn" for c in norm):
            norm = "".join(marks)
        mapped = "".join(final.get(c, c) for c in norm)
        if not mapped.strip() or any(c.isspace() for c in mapped):
            continue
        # A letter plus its marks is one character, not two: `ذٰ` is
        # `ذ` with a superscript alef and `اً` is `ا` with a fathatan. Requiring
        # every char to be a letter dropped those, and requiring a pure mark
        # dropped all but the harakat.
        if any(unicodedata.category(c)[0] not in "LM" for c in mapped):
            continue
        entries.append((cp, mapped))

entries.sort()

# `normalize_char` asks `alphabet_char` first and only then `presentation::expand`,
# so a form whose character `ALPHABET_GROUPS` already covers can never reach this
# table. 199 of the 728 rows were such dead entries: `normalize('ﭐ')` returned `ا`
# from the alphabet table, never the `ٱ` this file mapped it to. Skip them so a
# regeneration shrinks the table instead of restoring the dead weight.
_alphabet = pathlib.Path(_root, "src", "normalize_ops.rs").read_text(encoding="utf-8")
_alphabet_block = _alphabet[
    _alphabet.index("const ALPHABET_GROUPS") : _alphabet.index("];", _alphabet.index("const ALPHABET_GROUPS"))
]
covered = set()
for source in re.findall(r'\("([^"]*)",', _alphabet_block):
    covered.update(source)

reachable = [(cp, mapped) for cp, mapped in entries if chr(cp) not in covered]
skipped = len(entries) - len(reachable)
print("entries:", len(entries), "skipped (covered by ALPHABET_GROUPS):", skipped)

entries = reachable

def rust_str(s):
    out = []
    for ch in s:
        if ch in '"\\':
            out.append("\\" + ch)
        elif 0x20 <= ord(ch) < 0x7F:
            out.append(ch)
        else:
            out.append("\\u{%04X}" % ord(ch))
    return "".join(out)

lines = []
lines.append("//! Decomposition of the Arabic presentation forms (Unicode blocks")
lines.append("//! `FB50–FDFF` and `FE70–FEFF`) into the Persian letters they display.")
lines.append("//!")
lines.append("//! Generated from Unicode `NFKC` decompositions, with the normalizer's own")
lines.append("//! `ك`→`ک`, `ي`→`ی` and `ۀ`→`ه` mappings applied, so a decomposed form and the")
lines.append("//! character the normalizer would have produced agree. Regenerate with")
lines.append("//! `scripts/gen_presentation_forms.py` when the Unicode version moves.")
lines.append("")
lines.append("/// Presentation form to its Persian spelling, sorted by code point.")
lines.append("pub(crate) const PRESENTATION_FORMS: &[(char, &str)] = &[")
for cp, mapped in entries:
    lines.append('    (\'\\u{%04X}\', "%s"),' % (cp, rust_str(mapped)))
lines.append("];")
lines.append("")
lines.append("/// The Persian spelling of a presentation form, or `None` for any other char.")
lines.append("#[inline]")
lines.append("pub(crate) fn expand(ch: char) -> Option<&'static str> {")
lines.append("    PRESENTATION_FORMS")
lines.append("        .binary_search_by_key(&ch, |&(form, _)| form)")
lines.append("        .ok()")
lines.append("        .map(|index| PRESENTATION_FORMS[index].1)")
lines.append("}")

path = os.path.join(_root, "src", "presentation.rs")
with open(path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("wrote", path)
