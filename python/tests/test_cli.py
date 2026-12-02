"""The console script runs the Rust command line (`src/cli.rs`).

Behaviour is tested once, in `tests/cli.rs`; these only check that the Python
entry point reaches it with the arguments, stdin, stdout and exit status intact.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import rishe


def rishe_cli(*args, stdin="", env=None):
    done = subprocess.run(
        [sys.executable, "-m", "rishe", *args],
        input=stdin.encode("utf-8"),
        capture_output=True,
        env=env,
    )
    return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8")


class CliTest(unittest.TestCase):
    def test_version_matches_the_package(self):
        self.assertEqual(rishe_cli("--version")[:2], (0, f"rishe {rishe.__version__}\n"))

    def test_text_comes_from_arguments_or_stdin(self):
        self.assertEqual(rishe_cli("normalize", "مي روم")[:2], (0, "می‌روم\n"))
        self.assertEqual(rishe_cli("normalize", stdin="مي روم\n")[:2], (0, "می‌روم\n"))

    def test_json_output(self):
        code, out, _ = rishe_cli("tokenize", "--json", "کتاب خوب")
        self.assertEqual((code, json.loads(out)), (0, ["کتاب", "خوب"]))

    def test_exit_statuses(self):
        code, _, err = rishe_cli("bogus")
        self.assertEqual(code, 2)
        self.assertIn("bogus", err)
        self.assertEqual(rishe_cli("date", "not a date")[0], 1)

    def test_serve_answers_each_line(self):
        request = json.dumps({"command": "normalize", "text": "مي روم"}) + "\n"
        code, out, _ = rishe_cli("serve", stdin=request * 2)
        self.assertEqual(code, 0)
        replies = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(replies, [{"ok": True, "result": "می‌روم"}] * 2)

    def test_hub_list_reads_the_cache_python_points_at(self):
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, RISHE_HOME=root)
            code, out, _ = rishe_cli("hub", "list", env=env)
        self.assertEqual(code, 0)
        self.assertIn("pos-compact\tmissing\tpack", out)


if __name__ == "__main__":
    unittest.main()
