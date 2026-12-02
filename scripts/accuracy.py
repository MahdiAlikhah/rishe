"""Score Rishe's tokenizer, lemmatizer and sentence splitter against UD Persian gold data.

    python scripts/accuracy.py           # print the scores
    python scripts/accuracy.py --check   # also fail if any score fell below its floor

Needs only the installed `rishe` package. The UD test sets are pinned to a
release and verified by digest, so a floor compares like with like. A floor is
the last measured score: raise it when a change improves the score, and treat a
drop as a regression to fix rather than a floor to lower.

`scripts/benchmark.py` compares against Hazm and Shekar; this is the gate.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from rishe import Pipeline

CORPORA = Path(__file__).resolve().parents[1] / "data" / "corpora"
UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Persian-{0}/r2.16/fa_{1}-ud-test.conllu"
SETS = {
    "UD-Seraji": ("Seraji", "seraji", "92a6a499269fbec2"),
    "UD-PerDT": ("PerDT", "perdt", "c8a7738b9cdf1e9b"),
}
FLOORS = {
    ("UD-Seraji", "token F1"): 1.0,
    ("UD-Seraji", "lemma"): 0.9265,
    ("UD-PerDT", "token F1"): 0.9988,
    ("UD-PerDT", "lemma"): 0.9362,
    ("UD-Seraji", "sent F1"): 0.9853,
    ("UD-PerDT", "sent F1"): 0.9978,
}


def fetch(repo: str, name: str, digest: str) -> str:
    path = CORPORA / f"fa_{name}-ud-test.r2.16.conllu"
    if not path.exists():
        CORPORA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(UD.format(repo, name), path)
    data = path.read_bytes()
    found = hashlib.sha256(data).hexdigest()[:16]
    if found != digest:
        sys.exit(f"{path} has digest {found}, expected {digest}; delete it to refetch")
    return data.decode("utf-8")


def sentences(conllu: str):
    """-> [(text, surface tokens, [(word, lemma)])], multiword tokens kept whole."""
    out = []
    for block in conllu.split("\n\n"):
        text, surface, words, mwt_end = None, [], [], 0
        for line in block.splitlines():
            if line.startswith("# text = "):
                text = line[len("# text = "):].strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if "." in cols[0]:  # empty node
                continue
            if "-" in cols[0]:
                surface.append(cols[1])
                mwt_end = int(cols[0].split("-")[1])
                continue
            if int(cols[0]) > mwt_end:
                surface.append(cols[1])
            if cols[2] not in ("_", ""):
                words.append((cols[1], cols[2]))
        if text:
            out.append((text, surface, words))
    return out


def micro_f1(pairs) -> float:
    tp = fp = fn = 0
    for gold, pred in pairs:
        g, p = Counter(gold), Counter(pred)
        hit = sum((g & p).values())
        tp, fp, fn = tp + hit, fp + sum(p.values()) - hit, fn + sum(g.values()) - hit
    return 2 * tp / (2 * tp + fp + fn)


def sentence_f1(pipe: Pipeline, texts: list[str], window: int = 5) -> float:
    """Boundary F1 of `sent_tokenize` on runs of `window` gold sentences joined by a space."""
    hit = predicted = gold = 0
    for start in range(0, len(texts), window):
        chunk = texts[start:start + window]
        text = " ".join(chunk)
        expected, offset = set(), 0
        for sentence in chunk[:-1]:
            offset += len(sentence)
            expected.add(offset)
            offset += 1
        found, offset = set(), 0
        for sentence in [s.strip() for s in pipe.sent_tokenize(text)][:-1]:
            offset = text.find(sentence, offset) + len(sentence)
            found.add(offset)
        hit, predicted, gold = hit + len(expected & found), predicted + len(found), gold + len(expected)
    return 2 * hit / (predicted + gold)


def canon(lemma: str) -> str:
    return lemma.replace("‌", "").split("#")[0]  # UD verbs: "past#present"


def main() -> int:
    pipe = Pipeline()
    failed = []
    for label, (repo, name, digest) in SETS.items():
        data = sentences(fetch(repo, name, digest))
        words = [pair for _, _, pairs in data for pair in pairs]
        scores = {
            "token F1": micro_f1((gold, pipe.tokenize(text)) for text, gold, _ in data),
            "lemma": sum(canon(pipe.lemmatize(w)) == canon(g) for w, g in words) / len(words),
            "sent F1": sentence_f1(pipe, [text for text, _, _ in data]),
        }
        for metric, score in scores.items():
            floor = FLOORS[(label, metric)]
            mark = "" if score >= floor else f"  BELOW FLOOR {floor:.4f}"
            print(f"{label:10} {metric:9} {score:.4f}{mark}")
            if score < floor:
                failed.append(f"{label} {metric}")
    if "--check" in sys.argv and failed:
        print("regressed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
