import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rishe import Entity, ModelPack, Pipeline, SentenceEmbedder, TaggedToken, hub


def rishe_cli(*args, stdin=""):
    """Run the console script's code in a child, the way a shell would."""
    done = subprocess.run(
        [sys.executable, "-m", "rishe", *args], input=stdin.encode(), capture_output=True
    )
    return done.returncode, done.stdout.decode("utf-8")

PACK_ROOT = Path(os.environ["RISHE_TEST_PACK"]) if os.environ.get("RISHE_TEST_PACK") else None
DEPPARSE_PACK = (
    Path(os.environ["RISHE_TEST_DEPPARSE_PACK"])
    if os.environ.get("RISHE_TEST_DEPPARSE_PACK")
    else None
)
TINY_PACK = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny-pack"
TINY_VECTOR_PACK = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny-vector-pack"
)


class TinyVectorPackTest(unittest.TestCase):
    """A sentence-encoder pack: three ONNX inputs and no labels."""

    def test_sentence_pack_has_no_labels(self):
        pack = ModelPack(TINY_VECTOR_PACK)
        self.assertEqual(pack.task, "sentence")
        self.assertEqual(pack.labels(), [])

    def test_sentence_vector_is_normalized(self):
        pack = ModelPack(TINY_VECTOR_PACK)
        vector = pack.sentence_vector("a b")
        self.assertEqual(len(vector), 2)
        self.assertAlmostEqual(vector[0], 1.0, places=6)
        self.assertAlmostEqual(vector[1], 0.0, places=6)
        self.assertAlmostEqual(sum(value * value for value in vector) ** 0.5, 1.0, places=6)

    def test_sentence_vector_matches_reference(self):
        # The fixture concatenates token ids with segment ids, so the pooled
        # vector is [mean(ids), mean(segments)]. "a b" tokenizes to
        # [<s>, a, b, </s>] = [2, 4, 5, 3] with zero segments: mean [3.5, 0],
        # normalized to [1.0, 0.0]. Segment ids of ones would move the second
        # component to about 0.2747.
        pack = ModelPack(TINY_VECTOR_PACK)
        for text in ("a b", "b", "a"):
            vector = pack.sentence_vector(text)
            self.assertAlmostEqual(vector[0], 1.0, places=6, msg=text)
            self.assertAlmostEqual(vector[1], 0.0, places=6, msg=text)

    def test_sentence_vector_rejects_empty_text(self):
        pack = ModelPack(TINY_VECTOR_PACK)
        with self.assertRaisesRegex(ValueError, "no tokens"):
            pack.sentence_vector("   ")

    def test_sentence_vectors_keeps_one_vector_per_text(self):
        pack = ModelPack(TINY_VECTOR_PACK)
        texts = ["a b", "a"]
        vectors = pack.sentence_vectors(texts)
        self.assertEqual(len(vectors), len(texts))
        for text, vector in zip(texts, vectors):
            self.assertEqual(vector, pack.sentence_vector(text), text)

    def test_a_tagging_pack_cannot_produce_vectors(self):
        # A POS pack returns hidden states too, so pooling them used to yield a
        # unit vector that looked like an embedding and meant nothing.
        pack = ModelPack(TINY_PACK)
        with self.assertRaisesRegex(ValueError, "cannot produce vectors"):
            pack.sentence_vector("good bad")


class SentenceEmbedderTest(unittest.TestCase):
    """The wrapper refuses a pack that is not a sentence encoder."""

    def test_loads_a_sentence_pack(self):
        encoder = SentenceEmbedder(TINY_VECTOR_PACK)
        self.assertEqual(encoder.task, "sentence")
        self.assertEqual(encoder.max_len, 16)

    def test_embed_matches_the_pack(self):
        encoder = SentenceEmbedder(TINY_VECTOR_PACK)
        self.assertEqual(encoder.embed("a b"), ModelPack(TINY_VECTOR_PACK).sentence_vector("a b"))

    def test_similarity_of_a_text_with_itself_is_one(self):
        encoder = SentenceEmbedder(TINY_VECTOR_PACK)
        self.assertAlmostEqual(encoder.similarity("a b", "a b"), 1.0, places=6)

    def test_rank_puts_the_best_match_first(self):
        encoder = SentenceEmbedder(TINY_VECTOR_PACK)
        # Every text in this fixture pools to the same vector, so this pins the
        # ordering contract rather than a discriminating score.
        ranked = encoder.rank("a b", ["a", "b"])
        self.assertEqual([text for _, text in ranked], ["a", "b"])
        self.assertAlmostEqual(ranked[0][0], 1.0, places=6)

    def test_a_tagging_pack_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not a sentence encoder"):
            SentenceEmbedder(TINY_PACK)


class TinyPackTest(unittest.TestCase):
    def test_tiny_pack(self):
        pack = ModelPack(TINY_PACK)
        self.assertEqual(pack.task, "pos")
        labels = [(item.text, item.label) for item in pack.tags("good bad")]
        self.assertEqual(labels, [("good", "A"), ("bad", "B")])
        self.assertEqual(pack.tags("good bad")[0].start, 0)

        pipe = Pipeline(pos_pack=TINY_PACK)
        self.assertEqual(pipe.pos("good bad")[1].tag, "B")

    def test_cli_serve_tiny_pack(self):
        request = json.dumps({"command": "pos", "text": "good bad"}) + "\n"
        code, output = rishe_cli("serve", "--pos-pack", str(TINY_PACK), stdin=request)
        self.assertEqual(code, 0)
        response = json.loads(output.strip())
        self.assertTrue(response["ok"])
        self.assertEqual(response["result"][1]["tag"], "B")


class PackCacheTest(unittest.TestCase):
    def test_the_python_hub_reaches_the_rust_cache(self):
        self.assertEqual(hub.PACKS["depparse-compact"], "depparse")
        self.assertIn("model.onnx", hub.PACK_REQUIRED)
        self.assertEqual(len(hub.MODELS["rishe-embed-fa-300-v2"].sha256), 64)
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"RISHE_HOME": root}):
                self.assertEqual(hub.cache_dir(), Path(root) / "models")
                self.assertIsNone(hub.cached("pos-compact"))
                self.assertIsNone(hub.info("rishe-embed-fa-300-v2"))
                self.assertFalse(hub.verify("pos-compact"))
                self.assertFalse(hub.remove("pos-compact"))
                self.assertFalse(hub.unlock("pos-compact"))
                with self.assertRaises(FileNotFoundError):
                    hub.path("ner-compact")
                for bad in (
                    lambda: hub.cached("unknown"),
                    lambda: hub.pull("unknown"),
                    lambda: hub.pull("pos-compact", sha256="0" * 64),
                    lambda: hub.pull("https://example.com/m.vec", sha256="not-hex"),
                    lambda: hub.pull("ftp://example.com/m.vec", sha256="0" * 64),
                ):
                    with self.assertRaises(ValueError):
                        bad()

    def test_a_directory_at_the_cache_path_is_not_a_cached_model(self):
        """`cached` used `exists()`, so a directory counted as a pulled model.

        `hub path` then returned the directory with exit 0 while the Rust binary
        exited 1, and `hub verify` leaked a PermissionError where the contract
        says the word `invalid` goes to stdout.
        """
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"RISHE_HOME": root}):
                target = Path(root) / "models" / "rishe-embed-fa-300-v2.rvec"
                target.mkdir(parents=True)
                self.assertIsNone(hub.cached("rishe-embed-fa-300-v2"))
                with self.assertRaises(FileNotFoundError):
                    hub.path("rishe-embed-fa-300-v2")
                self.assertIsNone(hub.info("rishe-embed-fa-300-v2"))

    def test_remove_and_info_see_a_partial_model_download(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"RISHE_HOME": root}):
                models = Path(root) / "models"
                models.mkdir(parents=True)
                part = models / "rishe-embed-fa-300.vec.part"
                part.write_bytes(b"half a download")

                # info reports the bytes on disk instead of claiming the model is absent.
                info = hub.info("rishe-embed-fa-300")
                self.assertIsNotNone(info)
                self.assertTrue(info["partial"])
                self.assertEqual(info["path"], str(part))
                self.assertEqual(info["bytes"], len(b"half a download"))

                # remove deletes the part file, so the disk space is actually freed.
                self.assertTrue(hub.remove("rishe-embed-fa-300"))
                self.assertFalse(part.exists())
                self.assertIsNone(hub.info("rishe-embed-fa-300"))
                self.assertFalse(hub.remove("rishe-embed-fa-300"))

    def test_info_always_carries_the_partial_key(self):
        """A caller writes one check, not `info.get("partial", False)`."""
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"RISHE_HOME": root}):
                models = Path(root) / "models"
                models.mkdir(parents=True)
                cached = models / "rishe-embed-fa-300.vec"
                cached.write_bytes(b"a cached model")

                info = hub.info("rishe-embed-fa-300")
                self.assertIsNotNone(info)
                self.assertIn("partial", info)
                self.assertFalse(info["partial"])
                self.assertEqual(
                    sorted(info), ["bytes", "kind", "name", "partial", "path"]
                )

    def test_remove_and_info_see_a_partial_pack(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"RISHE_HOME": root}):
                pack = Path(root) / "models" / "pos-compact"
                pack.mkdir(parents=True)
                (pack / "labels.json").write_bytes(b"{}")

                # A half-pulled pack directory is not "missing": it occupies disk.
                info = hub.info("pos-compact")
                self.assertIsNotNone(info)
                self.assertTrue(info["partial"])
                self.assertEqual(info["kind"], "pack")
                self.assertEqual(info["bytes"], len(b"{}"))

                self.assertTrue(hub.remove("pos-compact"))
                self.assertFalse(pack.exists())
                self.assertIsNone(hub.info("pos-compact"))

    def test_a_missing_pack_raises_file_not_found(self):
        """`API_CONVENTIONS.md` promises FileNotFoundError, not a generic ValueError."""
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "nope"
            with self.assertRaises(FileNotFoundError):
                ModelPack(str(missing))
            with self.assertRaises(FileNotFoundError):
                Pipeline(pos_pack=str(missing))
            # A directory that exists but is not a pack is a different error.
            present = Path(root) / "empty"
            present.mkdir()
            with self.assertRaises(ValueError):
                ModelPack(str(present))


@unittest.skipUnless(
    DEPPARSE_PACK is not None and DEPPARSE_PACK.is_dir(),
    "RISHE_TEST_DEPPARSE_PACK is not set",
)
class DependencyParseTest(unittest.TestCase):
    def test_depparse(self):
        pipe = Pipeline(depparse_pack=DEPPARSE_PACK)
        dependencies = pipe.depparse("کتاب‌های خوب را به دوستانم می‌دهم.")
        self.assertTrue(dependencies)
        self.assertEqual(
            sum(item.head is None for item in dependencies),
            1,
        )
        for item in dependencies:
            if item.head is not None:
                self.assertLess(item.head, len(dependencies))
        batch = pipe.depparse_batch(["کتاب خوب است.", "به تهران رفت."])
        self.assertEqual(len(batch), 2)

    def test_cli_depparse(self):
        code, output = rishe_cli(
            "depparse", "--pack", str(DEPPARSE_PACK), "--json", "کتاب‌های خوب را به دوستانم می‌دهم."
        )
        self.assertEqual(code, 0)
        rows = json.loads(output)
        self.assertEqual(sum(row["head"] is None for row in rows), 1)
        self.assertTrue(all("relation" in row for row in rows))


@unittest.skipUnless(PACK_ROOT is not None and PACK_ROOT.is_dir(), "RISHE_TEST_PACK is not set")
class ModelPackTest(unittest.TestCase):
    def test_pos(self):
        pack = ModelPack(str(PACK_ROOT / "pos"))
        self.assertEqual(pack.task, "pos")
        self.assertEqual(pack.max_len, 192)
        self.assertEqual(len(pack.labels()), 16)
        words = ["کتاب‌های", "خوب", "را", "به", "دوستانم", "می‌دهم"]
        result = pack.tags_from_words(words)
        self.assertEqual([word for word, _ in result], words)
        self.assertEqual(result[0][1], "NOUN")
        self.assertEqual(result[1][1], "ADJ")
        self.assertEqual(result[-1][1], "VERB")
        self.assertTrue(pack.tags("کتاب‌های خوب"))

    def test_ner(self):
        pack = ModelPack(str(PACK_ROOT / "ner"))
        self.assertEqual(pack.task, "ner")
        self.assertEqual(len(pack.labels()), 21)
        result = pack.tags_from_words(["سرلشگر", "فیروزآبادی", "به", "پادشاه", "عربستان", "گفت"])
        self.assertEqual(len(result), 6)
        self.assertTrue(all(label in pack.labels() for _, label in result))
        self.assertTrue(any(label != "O" for _, label in result))

    def test_packs_and_their_results_pickle(self):
        path = str(PACK_ROOT / "pos")
        text = "کتاب‌های خوب"
        pack = ModelPack(path)
        fields = [(token.text, token.tag, token.start, token.end) for token in pack.tags(text)]
        for tags in (
            pickle.loads(pickle.dumps(pack.tags(text))),
            pickle.loads(pickle.dumps(pack)).tags(text),
            pickle.loads(pickle.dumps(Pipeline(pos_pack=path))).pos(text),
        ):
            self.assertEqual([(t.text, t.tag, t.start, t.end) for t in tags], fields)

    def test_arabic_letters_get_the_same_tags(self):
        persian = "علی اکبری در تهران زندگی می کند"
        arabic = persian.replace("ی", "\u064a").replace("ک", "\u0643")
        pack = ModelPack(str(PACK_ROOT / "ner"))
        self.assertEqual(
            [(token.label, token.start, token.end) for token in pack.tags(arabic)],
            [(token.label, token.start, token.end) for token in pack.tags(persian)],
        )
        # The text comes back as the caller wrote it.
        self.assertEqual(pack.entities(arabic)[0].text, arabic[:9])

    def test_ezafe(self):
        pack = ModelPack(str(PACK_ROOT / "ezafe"))
        self.assertEqual(pack.task, "ezafe")
        self.assertEqual(pack.max_len, 128)
        result = pack.tags_from_words(["کتابخانه", "مرکزی", "دانشگاه", "شریف"])
        self.assertEqual(len(result), 4)
        self.assertTrue(all(label in {"NO_EZAFE", "EZAFE"} for _, label in result))

    def test_typed_tokens_and_entities(self):
        pos = ModelPack(str(PACK_ROOT / "pos"))
        tokens = pos.tags("کتاب‌های خوب")
        self.assertIsInstance(tokens[0], TaggedToken)
        self.assertEqual(tokens[0].text, "کتاب‌های")
        self.assertEqual(tokens[0].tag, "NOUN")
        self.assertEqual((tokens[0].start, tokens[0].end), (0, 8))

        ner = ModelPack(str(PACK_ROOT / "ner"))
        entities = ner.entities("سرلشگر فیروزآبادی به پادشاه عربستان گفت.")
        self.assertTrue(any(entity.label == "PER" for entity in entities))
        self.assertTrue(any(entity.label == "LOC" for entity in entities))
        self.assertTrue(all(isinstance(entity, Entity) for entity in entities))

    def test_pipeline_packs(self):
        all_packs = Pipeline(
            pos_pack=str(PACK_ROOT / "pos"),
            ner_pack=str(PACK_ROOT / "ner"),
            ezafe_pack=str(PACK_ROOT / "ezafe"),
        )
        self.assertEqual(all_packs.pos("کتاب‌های خوب")[0].tag, "NOUN")
        self.assertTrue(all_packs.ner("فیروزآبادی گفت."))
        self.assertTrue(all_packs.ezafe("کتابخانه مرکزی"))

        pos = Pipeline(pos_pack=str(PACK_ROOT / "pos"))
        self.assertEqual(pos.pos("کتاب‌های خوب")[0].tag, "NOUN")

        ner = Pipeline(ner_pack=str(PACK_ROOT / "ner"))
        self.assertTrue(any(entity.label == "PER" for entity in ner.ner("فیروزآبادی گفت.")))

        ezafe = Pipeline(ezafe_pack=str(PACK_ROOT / "ezafe"))
        self.assertTrue(ezafe.ezafe("کتابخانه مرکزی"))

        with self.assertRaises(ValueError):
            Pipeline().pos("متن")

    def test_batch_and_task_validation(self):
        pipe = Pipeline(
            pos_pack=str(PACK_ROOT / "pos"),
            ner_pack=str(PACK_ROOT / "ner"),
            ezafe_pack=str(PACK_ROOT / "ezafe"),
        )
        pos = pipe.pos_batch(["کتاب‌های خوب", "خوب است"])
        self.assertEqual(len(pos), 2)
        self.assertEqual(pos[0][0].tag, "NOUN")

        ner = pipe.ner_batch(["فیروزآبادی گفت.", "عربستان جای خوبی است."])
        self.assertEqual(len(ner), 2)
        self.assertTrue(any(entity.label == "PER" for entity in ner[0]))

        ezafe = pipe.ezafe_batch(["کتابخانه مرکزی", "دانشگاه شریف"])
        self.assertEqual(len(ezafe), 2)

        pack = ModelPack(str(PACK_ROOT / "pos"))
        self.assertEqual(len(pack.tags_batch(["کتاب‌های خوب", "خوب است"])), 2)

        with self.assertRaises(ValueError):
            Pipeline(pos_pack=str(PACK_ROOT / "ner"))

    def test_path_inputs(self):
        pack = ModelPack(PACK_ROOT / "pos")
        self.assertEqual(pack.task, "pos")

        pipe = Pipeline(pos_pack=PACK_ROOT / "pos")
        self.assertEqual(pipe.pos("کتاب‌های خوب")[0].tag, "NOUN")

    def test_cli_serve_pack(self):
        request = json.dumps({"command": "pos", "text": "کتاب‌های خوب"}) + "\n"
        code, output = rishe_cli("serve", "--pos-pack", str(PACK_ROOT / "pos"), stdin=request)
        self.assertEqual(code, 0)
        response = json.loads(output.strip())
        self.assertTrue(response["ok"])
        self.assertEqual(response["result"][0]["tag"], "NOUN")

    def test_cli_pack(self):
        code, output = rishe_cli("pos", "--pack", str(PACK_ROOT / "pos"), "کتاب‌های خوب")
        self.assertEqual(code, 0)
        self.assertIn("NOUN", output)


class SentenceEmbedderEdgeTest(unittest.TestCase):
    def test_rejects_bare_str_and_accepts_generator(self):
        from rishe import SentenceEmbedder

        fixture = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny-vector-pack"
        embedder = SentenceEmbedder(fixture)
        with self.assertRaises(TypeError):
            embedder.embed_batch("ab")
        with self.assertRaises(TypeError):
            embedder.rank("a", "ab")
        ranked = embedder.rank("a", (w for w in ["a", "b"]))
        self.assertEqual(len(ranked), 2)


if __name__ == "__main__":
    unittest.main()
