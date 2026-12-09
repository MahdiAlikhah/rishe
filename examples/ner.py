"""Extract named entities with the optional NER pack.

    rishe hub pull ner-compact
    python examples/ner.py

Pass a pack directory as the first argument to use one outside the hub cache.
"""

import sys
from collections import defaultdict

from rishe import Pipeline, hub

TEXTS = [
    "علی دیروز از تهران به دانشگاه شریف رفت.",
    "سازمان ملل متحد جلسه‌ای در نیویورک برگزار کرد.",
]


def main() -> int:
    # Persian output on Windows consoles defaults to a legacy code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    pack = sys.argv[1] if len(sys.argv) > 1 else hub.path("ner-compact")
    pipe = Pipeline(ner_pack=pack)

    by_label = defaultdict(set)
    for text, entities in zip(TEXTS, pipe.ner_batch(TEXTS)):
        print(text)
        for ent in entities:
            print(f"  {ent.label:<5} {ent.text}  [{ent.start}:{ent.end}]")
            assert text[ent.start:ent.end].split() == ent.text.split()
            by_label[ent.label].add(ent.text)

    print("\nby label:", {label: sorted(names) for label, names in by_label.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
