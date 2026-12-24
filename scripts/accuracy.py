"""Score Rishe's tokenizer, lemmatizer and sentence splitter against UD Persian gold data.

    python scripts/accuracy.py           # print the scores
    python scripts/accuracy.py --check   # also fail if any score fell below its floor

Needs only the installed `rishe` package. The UD test sets are pinned to a
release and verified by digest, so a floor compares like with like. A floor is
the last measured score: raise it when a change improves the score, and treat a
drop as a regression to fix rather than a floor to lower.

`lemma` feeds each gold word to `lemmatize` on its own, so it cannot see context.
`lemma (sentence)` runs `process` on the whole sentence and compares the aligned
lemmas; that is the metric to read for anything context-aware. It is reported
separately because it cannot be compared with `lemma`: UD splits clitics
(`کشور` + `مان`) where Rishe keeps one token, and `process` normalizes first, so
the two disagree on some tokens for reasons that are not errors.

`spell kept` and `formal kept` measure harm, not skill: the treebanks are edited
formal text, so `spell_correct` should leave a word alone and `process` should
return the sentence it was given. A few changes are right (the text does hold
colloquial words), so neither can reach 1.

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
    ("UD-Seraji", "lemma"): 0.9556,
    ("UD-PerDT", "token F1"): 0.9988,
    ("UD-PerDT", "lemma"): 0.9639,
    ("UD-Seraji", "sent F1"): 0.9853,
    ("UD-PerDT", "sent F1"): 0.9978,
    # Measured on aligned tokens only; see the module docstring for why this is
    # not comparable with `lemma`. Raise when a change improves it.
    ("UD-Seraji", "lemma (sentence)"): 0.9503,
    ("UD-PerDT", "lemma (sentence)"): 0.9535,
    ("UD-Seraji", "spell kept"): 0.99,
    ("UD-PerDT", "spell kept"): 0.99,
    ("UD-Seraji", "formal kept"): 0.97,
    ("UD-PerDT", "formal kept"): 0.98,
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


def sentence_lemma(pipe: Pipeline, data) -> tuple[float, int, int]:
    """Lemma accuracy of `process`, comparing only tokens that align.

    -> (accuracy, matched tokens, gold tokens)

    A plain zip is not enough: UD and Rishe disagree on tokenisation for ~15% of
    sentences (`کشور` + `مان` vs `کشورمان`), and a shifted comparison would score
    every later token in the sentence wrong. `SequenceMatcher` finds the
    substitutions and skips the insertions and deletions, so the number measures
    lemmas rather than the tokenizer.
    """
    from difflib import SequenceMatcher

    hit = matched = total = 0
    for text, _, words in data:
        doc = pipe.process(text)
        gold = [w for w, _ in words]
        total += len(gold)
        matcher = SequenceMatcher(None, gold, doc.tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace" and tag != "equal":
                continue
            for k in range(min(i2 - i1, j2 - j1)):
                matched += 1
                hit += canon(doc.lemmas[j1 + k]) == canon(words[i1 + k][1])
    return (hit / matched if matched else 0.0), matched, total


def selftest() -> int:
    """Check the aligner against hand-computed cases.

    The number this script reports is only as good as the alignment. A stale or
    over-eager `SequenceMatcher` pairing would compare a lemma against the wrong
    gold word and inflate the score, and nothing else in the repo would notice.
    """
    from difflib import SequenceMatcher

    def aligned(gold, pred):
        """The opcodes the scorer keeps: equal and replace, index-by-index."""
        m = SequenceMatcher(None, gold, pred, autojunk=False)
        return [(tag, i1, i2, j1, j2) for tag, i1, i2, j1, j2 in m.get_opcodes()
                if tag in ("equal", "replace")]

    # A pure substitution is compared, not skipped.
    assert aligned(["a", "b"], ["a", "c"])[1][0] == "replace"
    # An insertion in the prediction must not shift the comparison:
    # `کشور` + `مان` (gold) is one token `کشورمان` (predicted), split the other way.
    ops = aligned(["کشور", "مان", "و"], ["کشورمان", "و"])
    assert [op[0] for op in ops] == ["replace", "equal"], ops
    # The `equal` run still pairs the right indices.
    assert ops[1][1:] == (2, 3, 1, 2), ops
    # A deletion (gold has a token the prediction merged away) is skipped.
    assert [op[0] for op in aligned(["x", "y"], ["xy"])] == ["replace"]

    # And the scorer itself, on a fabricated pipeline, gives a known number.
    class Fake:
        lemmas = ["A", "B"]
        tokens = ["a", "b"]

        def process(self, _text):
            return self

    score, matched, total = sentence_lemma(Fake(), [("t", [], [("a", "A"), ("b", "B")])])
    assert (score, matched, total) == (1.0, 2, 2), (score, matched, total)
    print("accuracy: selftest ok")
    return 0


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
        aligned, matched, total = sentence_lemma(pipe, data)
        scores["lemma (sentence)"] = aligned
        forms = [pipe.normalize(word) for word, _ in words]
        scores["spell kept"] = sum(pipe.spell_correct(w) == w for w in forms) / len(forms)
        texts = [pipe.normalize(text) for text, _, _ in data]
        scores["formal kept"] = sum(pipe.process(t).formal_text == t for t in texts) / len(texts)
        for metric, score in scores.items():
            floor = FLOORS[(label, metric)]
            mark = "" if score >= floor else f"  BELOW FLOOR {floor:.4f}"
            print(f"{label:10} {metric:17} {score:.4f}{mark}")
            if score < floor:
                failed.append(f"{label} {metric}")
        # Alignment coverage, so a drop here is visible rather than hidden.
        print(f"{label:10} {'  aligned tokens':17} {matched}/{total} "
              f"({matched / total:.1%} of gold)")
    if "--check" in sys.argv and failed:
        print("regressed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
