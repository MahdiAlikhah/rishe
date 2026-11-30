"""Regenerate the 0-9 rows of `DIGIT_GROUPS` in src/normalize_ops.rs.

Run from anywhere: ``python scripts/gen_digit_groups.py``. Rewrites the block in
place and prints the row count, so a Unicode bump is one command and a diff.

The rule: a character is the digit N when its NFKC form is exactly the ASCII digit
N. That covers ASCII, fullwidth, subscript, superscript, circled, mathematical
variants and segmented digits in one predicate, instead of the hand-picked lists
the table used to carry -- those listed `𝟚` but not `𝟛`, and no fullwidth or
subscript form at all, so `normalize` and `mask --maskers digits` disagreed and
`１２۳` was never redacted.

The 10..20 rows are left alone: they map one character to two digits, which this
rule cannot express.
"""

import pathlib
import re
import unicodedata
from collections import defaultdict

PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
ARABIC = "٠١٢٣٤٥٦٧٨٩"

PATH = pathlib.Path(__file__).resolve().parent.parent / "src" / "normalize_ops.rs"


def main() -> int:
    table = PATH.read_text(encoding="utf-8")
    start = table.index("const DIGIT_GROUPS")
    open_marker = table.index("&[\n", start) + 3
    close_marker = table.index("\n];", start)
    block = table[open_marker:close_marker]

    # Rows are `("chars", "target")`; a one-character target is a 0-9 row and is
    # rebuilt from this rule plus whatever it already listed, anything longer
    # (10..20) is kept verbatim. Old entries are kept because the rule is narrower
    # than the hand-written rows in places: `⑴` and `⒈` decompose to "(1)" and
    # "1." rather than to a bare digit, so the predicate alone would drop them.
    groups = defaultdict(set)
    for source, target in re.findall(r'\("([^"]*)",\s*"([^"]*)"\)', block):
        groups[target].update(source)

    # From U+0000, not U+0080: the ASCII digits are mapped too (`1` -> `۱`), and
    # starting at 0x80 silently dropped them from every row.
    for cp in range(0x00, 0x110000):
        norm = unicodedata.normalize("NFKC", chr(cp))
        if len(norm) == 1 and norm in "0123456789":
            groups[PERSIAN[int(norm)]].add(chr(cp))

    for digit in "0123456789":
        groups[PERSIAN[int(digit)]].update({PERSIAN[int(digit)], ARABIC[int(digit)]})

    rows = []
    for target in sorted(groups, key=lambda key: (len(key), key)):
        # Sorted by code point so a regeneration is a stable diff, not a shuffle.
        chars = "".join(sorted(groups[target], key=ord))
        rows.append(f'    ("{chars}", "{target}"),')

    PATH.write_text(
        table[:open_marker] + "\n".join(rows) + table[close_marker:], encoding="utf-8"
    )
    print(f"DIGIT_GROUPS: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
