"""The hub registry is written twice, in Rust and in Python; fail if they differ."""

import re
import unittest
from pathlib import Path

from rishe import hub

RUST = (Path(__file__).resolve().parents[2] / "src" / "hub.rs").read_text(encoding="utf-8")


def _block(name):
    return re.search(rf"const {name}: [^=]+= &\[(.*?)\];", RUST, re.S).group(1)


def _strings(text):
    return re.findall(r'"([^"]*)"', text)


class RegistryParityTest(unittest.TestCase):
    def test_models_match_the_rust_table(self):
        # The size is the fifth field and is a bare integer, so it is read
        # alongside each name's four strings rather than through `_strings`.
        block = _block("MODELS")
        entries = re.findall(
            r'\(\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*([0-9_]+),?\s*\)',
            block,
            re.S,
        )
        parsed = {
            name: hub.Model(url, sha, filename, int(size.replace("_", "")))
            for name, url, sha, filename, size in entries
        }
        self.assertEqual(parsed, hub.MODELS)

    def test_packs_match_the_rust_table(self):
        values = _strings(_block("PACKS"))
        self.assertEqual(dict(zip(values[::2], values[1::2])), hub.PACKS)

    def test_standalone_packs_match_the_rust_table(self):
        """The third table was never checked, so a pack added to one side only
        stayed green: the two binaries listed different registries."""
        values = _strings(_block("STANDALONE_PACKS"))
        parsed = {
            values[i]: tuple(values[i + 1:i + 4])
            for i in range(0, len(values), 4)
        }
        self.assertEqual(parsed, hub.STANDALONE_PACKS)

    def test_shared_constants_match_the_rust_table(self):
        base = re.search(r'const PACK_BASE: &str = "([^"]*)"', RUST).group(1)
        manifest = re.search(r'const PACK_MANIFEST_SHA256: &str =\s*"([^"]*)"', RUST)
        required = _strings(
            re.search(r"const PACK_REQUIRED: \[&str; \d+\] = \[(.*?)\];", RUST, re.S).group(1)
        )
        self.assertEqual(base, hub.PACK_BASE)
        self.assertEqual(manifest.group(1), hub.PACK_MANIFEST_SHA256)
        self.assertEqual(tuple(required), hub.PACK_REQUIRED)

    def test_the_manifest_schema_matches(self):
        """Both readers must accept the same index version.

        The version is the contract between an older client and a newer
        `manifest.json`; if the two constants drift, one of them misreads an
        index the other one refuses.
        """
        rust = re.search(r"const MANIFEST_SCHEMA: u64 = (\d+);", RUST).group(1)
        self.assertEqual(int(rust), hub.MANIFEST_SCHEMA)


if __name__ == "__main__":
    unittest.main()
