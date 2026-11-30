"""The hub registry is generated from src/hub.rs; fail when it is stale.

This used to re-parse `src/hub.rs` with regexes and compare the result against a
hand-written mirror in `hub.py`. That mirror is gone: `scripts/gen_hub_registry.py`
writes `python/rishe/_hub_registry.py` from the Rust tables, so the check is now
"is the generated file current", and a harmless reformat of `hub.rs` produces a
regeneration diff instead of a false failure.
"""

import subprocess
import sys
import unittest
from pathlib import Path

from rishe import _hub_registry

ROOT = Path(__file__).resolve().parents[2]


class GeneratedRegistryTest(unittest.TestCase):
    def test_the_generated_file_is_up_to_date(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gen_hub_registry.py"), "--check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(
            result.returncode,
            0,
            f"regenerate with scripts/gen_hub_registry.py:\n{result.stdout}{result.stderr}",
        )

    def test_every_entry_is_well_formed(self):
        # A malformed row in the Rust table would generate a file that imports but
        # resolves nothing, so assert the shape the rest of hub.py relies on.
        self.assertTrue(_hub_registry.MODELS)
        for name, url, sha256, filename, size in _hub_registry.MODELS:
            self.assertTrue(name and url and filename, name)
            self.assertTrue(url.startswith("https://"), name)
            self.assertRegex(sha256, r"^[0-9a-f]{64}$", name)
            self.assertGreater(size, 0, name)

        for name, task in _hub_registry.PACKS:
            self.assertTrue(name and task, name)

        for name, task, base, sha256 in _hub_registry.STANDALONE_PACKS:
            self.assertTrue(name and task, name)
            self.assertTrue(base.startswith("https://"), name)
            self.assertFalse(base.endswith("/"), name)
            self.assertRegex(sha256, r"^[0-9a-f]{64}$", name)

        self.assertRegex(_hub_registry.PACK_MANIFEST_SHA256, r"^[0-9a-f]{64}$")
        self.assertTrue(_hub_registry.PACK_REQUIRED)
        self.assertIsInstance(_hub_registry.MANIFEST_SCHEMA, int)


if __name__ == "__main__":
    unittest.main()
