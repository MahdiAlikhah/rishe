"""Clean a messy, informal Persian corpus: normalize, formalize, tokenize, lemmatize.

    python examples/informal_cleanup.py

Typical scraped text: Arabic ي/ك, missing half-spaces, colloquial spelling.
To strip links or emails first, see masking_keywords.py.
"""

import sys

import rishe

CORPUS = [
    "اون فردا ميگه ميرم خونه و يه كتاب ميخونه",
    "چیه این؟ من میخوام برم دانشگاه",
    "داره بارون میزنه، ببین",
]


def main() -> int:
    # Persian output on Windows consoles defaults to a legacy code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for raw, doc in zip(CORPUS, rishe.process_batch(CORPUS)):
        assert doc.formal_text != raw and len(doc.tokens) == len(doc.lemmas)
        print("raw:   ", raw)
        print("formal:", doc.formal_text)
        print("tokens:", doc.tokens)
        print("lemmas:", doc.lemmas)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
