import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import rishe
from rishe import cli
from rishe.cli import main

MODEL = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "mini-embed.vec"


class CliTest(unittest.TestCase):
    def run_cli(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(argv)
        return code, output.getvalue().strip()

    def test_stdin_keeps_the_document_and_drops_the_shell_newline(self):
        """`trim()` used to delete the blank line a heredoc starts with."""
        with mock.patch("sys.stdin", io.StringIO("\n\nمتن\n")):
            self.assertEqual(cli._read_text([]), "\n\nمتن")
        with mock.patch("sys.stdin", io.StringIO("  متن  \r\n")):
            self.assertEqual(cli._read_text([]), "  متن  ")

    def test_an_explicit_empty_string_is_not_stdin(self):
        """`rishe normalize ""` read stdin here and returned "" in the Rust binary."""
        with mock.patch("sys.stdin", io.StringIO("متن از stdin\n")):
            self.assertEqual(cli._read_text(""), "")
        with mock.patch("sys.stdin", io.StringIO("متن از stdin\n")):
            self.assertEqual(cli._read_text([""]), "")
        with mock.patch("sys.stdin", io.StringIO("متن از stdin\n")):
            self.assertEqual(cli._read_text(["-"]), "متن از stdin")
        with mock.patch("sys.stdin", io.StringIO("متن از stdin\n")):
            self.assertEqual(cli._read_text(None), "متن از stdin")

    def test_normalize(self):
        code, output = self.run_cli(["normalize", "مي كنم"])
        self.assertEqual(code, 0)
        self.assertEqual(output, "می‌کنم")

    def test_tokenize_json(self):
        code, output = self.run_cli(["tokenize", "سلام دنیا", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), ["سلام", "دنیا"])

    def test_lemmatize(self):
        code, output = self.run_cli(["lemmatize", "می‌روم", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output), ["رفت"])

    def test_mask(self):
        code, output = self.run_cli(
            ["mask", "به https://a.b برو", "--maskers", "url"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, "به <URL> برو")

    def test_mask_rejects_the_removed_stages_flag(self):
        # `--stages` was the deprecated spelling; 1.0.0 removed it.
        # `main` returns the status now instead of letting argparse's SystemExit
        # escape: the installed console script calls it directly, so an escaping
        # SystemExit skipped the broken-pipe guard and exited 120 on `| head`.
        self.assertEqual(main(["mask", "x", "--stages", "url"]), 2)

    def test_maskers_flag_replaces_the_defaults_and_repeats_append(self):
        """`--maskers` chooses the chain; it used to append to the defaults.

        Appending meant `--maskers stopwords` still masked URLs and emails, so the
        flag behaved differently from the Rust binary and from its own help.
        """
        line = "به https://a.b و info@a.co برو"
        code, output = self.run_cli(["mask", line, "--maskers", "stopwords"])
        self.assertEqual(code, 0)
        self.assertIn("https://a.b", output)
        self.assertIn("info@a.co", output)

        code, output = self.run_cli(
            ["mask", line, "--maskers", "url", "--maskers", "email"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, "به <URL> و <EMAIL> برو")

    def test_mask_never_corrupts_text_that_shares_a_shield(self):
        """The chain used `ژژ`/`چچ` as shields, and real words contain both."""
        for text in ("چچ", "غژژ", "فژژ", "سلام ژژ دنیا"):
            code, output = self.run_cli(["mask", text])
            self.assertEqual(code, 0)
            self.assertEqual(output, text)
        code, output = self.run_cli(
            ["mask", "info@a.co", "--mask-token", "[MASK]"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, "[MASK]")

    def test_several_positional_words_are_joined(self):
        """The Rust binary joins the words; Python used to exit 2."""
        code, output = self.run_cli(["normalize", "مي", "كنم"])
        self.assertEqual(code, 0)
        self.assertEqual(output, "می‌کنم")

    def test_every_pack_command_requires_pack(self):
        """pos/ner/ezafe fell back to the Hub cache while depparse required
        `--pack`; all four now follow the Rust rule."""
        for command in ("pos", "ner", "ezafe", "depparse"):
            code, _ = self.run_cli([command, "متن"])
            self.assertEqual(code, 1, command)

    def test_score_requires_pack_and_two_texts(self):
        """`score` follows the same explicit `--pack` rule as the tag commands."""
        code, _ = self.run_cli(["score", "query", "passage"])
        self.assertEqual(code, 1)
        # argparse owns the two-positional grammar, so a wrong count is exit 2.
        # Three texts is checked as well as one: a tuple `metavar` with
        # `nargs=2` raised TypeError instead of exiting 2 on Python 3.9-3.11,
        # because argparse there joins required-action names with `', '.join`.
        for texts in (["only-one"], ["a", "b", "c"]):
            self.assertEqual(main(["score"] + texts), 2, texts)

    def test_a_byte_order_mark_on_stdin_is_ignored(self):
        """`utf-8` keeps the BOM as part of the first word, so `rishe date` failed."""
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "date"],
            input="\ufeff1402/05/12".encode("utf-8"),
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        self.assertEqual(result.stdout.decode("utf-8").strip(), "2023-08-03")

    def test_invalid_utf8_on_stdin_is_an_error_not_a_traceback(self):
        """The stdin read used to sit outside the handler and crash; then it
        silently replaced the bytes while the Rust binary rejected them."""
        for command in ("date", "tokenize", "normalize"):
            result = subprocess.run(
                [sys.executable, "-m", "rishe.cli", command],
                input=b"\xff\xfe\xff",
                capture_output=True,
                check=False,
            )
            self.assertNotIn(b"Traceback", result.stderr, command)
            self.assertEqual(result.returncode, 1, command)

    def test_utf8_output_with_non_utf8_stdio(self):
        environment = dict(os.environ, PYTHONIOENCODING="cp1252")
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "normalize", "مي كنم"],
            capture_output=True,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        self.assertEqual(result.stdout.decode("utf-8").strip(), "می‌کنم")

    def test_embed_vector(self):
        code, output = self.run_cli(
            ["embed", "کتاب", "--model", str(MODEL), "--json"]
        )
        self.assertEqual(code, 0)
        vector = json.loads(output)
        self.assertEqual(len(vector), 8)
        self.assertAlmostEqual(vector[0], 0.07038601, places=5)

    def test_similar_returns_scored_rows(self):
        code, output = self.run_cli(
            ["similar", "کتاب", "--model", str(MODEL), "--top", "2", "--json"]
        )
        self.assertEqual(code, 0)
        rows = json.loads(output)
        self.assertEqual(len(rows), 2)
        self.assertIn("word", rows[0])
        self.assertIn("score", rows[0])

    def test_similarity_identical_words(self):
        code, output = self.run_cli(
            ["similarity", "کتاب", "کتاب", "--model", str(MODEL)]
        )
        self.assertEqual(code, 0)
        self.assertAlmostEqual(float(output), 1.0, places=5)

    def test_similar_unknown_word_exits_1(self):
        code, _ = self.run_cli(
            ["similar", "ناموجود", "--model", str(MODEL)]
        )
        self.assertEqual(code, 1)

    def test_serve_similarity(self):
        request = json.dumps({"command": "similarity", "a": "کتاب", "b": "کتاب"}) + "\n"
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(request)), redirect_stdout(output):
            code = main(["serve", "--model", str(MODEL)])
        self.assertEqual(code, 0)
        response = json.loads(output.getvalue().strip())
        self.assertTrue(response["ok"])
        self.assertAlmostEqual(response["result"]["score"], 1.0, places=5)

    def test_serve_without_model_reports_error(self):
        request = json.dumps({"command": "similar", "word": "کتاب"}) + "\n"
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(request)), redirect_stdout(output):
            code = main(["serve"])
        self.assertEqual(code, 0)
        response = json.loads(output.getvalue().strip())
        self.assertFalse(response["ok"])
        self.assertIn("no embedding model", response["error"])

    def test_serve_treats_a_wrong_typed_field_as_absent(self):
        # docs/serve-schema.md: a field of the wrong JSON type counts as absent.
        # The Rust binary behaves this way; this server must agree with it.
        text = "به info@a.co بنویس"
        default = rishe.mask(text)
        cases = [
            ({"command": "mask", "text": text, "maskers": "email"}, default),
            (
                {"command": "mask", "text": text, "maskers": [3, "email"]},
                rishe.mask(text, maskers=["email"]),
            ),
            ({"command": "mask", "text": text, "mask_token": 7}, default),
        ]
        payload = "".join(json.dumps(request) + "\n" for request, _ in cases)
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(payload)), redirect_stdout(output):
            code = main(["serve"])
        self.assertEqual(code, 0)
        responses = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(responses), len(cases))
        for response, (_, expected) in zip(responses, cases):
            self.assertTrue(response["ok"], response)
            self.assertEqual(response["result"], expected)

    def test_serve_similar_accepts_a_null_count(self):
        # `n` of the wrong type is absent, so the documented default of 5 applies.
        request = json.dumps({"command": "similar", "word": "کتاب", "n": None}) + "\n"
        output = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(request)), redirect_stdout(output):
            code = main(["serve", "--model", str(MODEL)])
        self.assertEqual(code, 0)
        response = json.loads(output.getvalue().strip())
        self.assertTrue(response["ok"], response)
        self.assertLessEqual(len(response["result"]), 5)

    def test_hub_path(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "models" / "rishe-embed-fa-300.vec"
            target.parent.mkdir(parents=True)
            target.write_text("1 1\nx 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"RISHE_HOME": root}):
                code, output = self.run_cli(["hub", "path", "rishe-embed-fa-300"])
        self.assertEqual(code, 0)
        self.assertTrue(output.endswith("rishe-embed-fa-300.vec"))


class ExitCodeContractTest(unittest.TestCase):
    """End-to-end exit statuses, shared with the Rust binary (docs/errors.md).

    0 is success (including ``--help``/``--version``), 2 is a usage error that
    argparse rejects, and 1 is every failure after a valid command line.
    """

    def run_cli(self, *argv, env=None):
        environment = dict(os.environ, **(env or {}))
        return subprocess.run(
            [sys.executable, "-m", "rishe.cli", *argv],
            input=b"",
            capture_output=True,
            check=False,
            env=environment,
        )

    def assert_exit(self, expected, *argv, env=None):
        result = self.run_cli(*argv, env=env)
        self.assertEqual(
            result.returncode,
            expected,
            result.stderr.decode("utf-8", "replace"),
        )
        return result

    def test_help_exits_0(self):
        result = self.assert_exit(0, "--help")
        self.assertIn("tokenize", result.stdout.decode("utf-8", "replace"))

    def test_no_arguments_exits_0(self):
        result = self.assert_exit(0)
        self.assertIn("usage", result.stdout.decode("utf-8", "replace").lower())

    def test_version_exits_0(self):
        for flag in ("--version", "-V"):
            result = self.assert_exit(0, flag)
            self.assertTrue(result.stdout.strip(), flag)

    def test_tokenize_exits_0(self):
        result = self.assert_exit(0, "tokenize", "سلام دنیا", "--json")
        self.assertEqual(json.loads(result.stdout.decode("utf-8")), ["سلام", "دنیا"])

    def test_date_exits_0(self):
        result = self.assert_exit(0, "date", "۱۲ مرداد ۱۴۰۲")
        self.assertEqual(result.stdout.decode("utf-8").strip(), "2023-08-03")

    def test_unknown_command_exits_2(self):
        self.assert_exit(2, "bogus")

    def test_unknown_option_exits_2(self):
        self.assert_exit(2, "tokenize", "سلام", "--bogus")

    def test_missing_option_value_exits_2(self):
        self.assert_exit(2, "similar", "کتاب", "--model")

    def test_wrong_argument_count_exits_2(self):
        self.assert_exit(2, "similarity", "کتاب")

    def test_missing_embedding_file_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "nope.vec"
            result = self.assert_exit(1, "embed", "کتاب", "--model", str(missing))
        self.assertIn("not found", result.stderr.decode("utf-8", "replace"))

    def test_corrupt_embedding_file_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            broken = Path(root) / "broken.vec"
            broken.write_text("this is not a word2vec header\n", encoding="utf-8")
            self.assert_exit(1, "embed", "کتاب", "--model", str(broken))

    def test_out_of_vocabulary_similar_exits_1(self):
        self.assert_exit(1, "similar", "ناموجود", "--model", str(MODEL))

    def test_out_of_vocabulary_similarity_exits_1(self):
        self.assert_exit(1, "similarity", "کتاب", "ناموجود", "--model", str(MODEL))

    def test_invalid_masker_exits_1(self):
        result = self.assert_exit(1, "mask", "سلام", "--maskers", "bogus")
        self.assertIn("unknown masker", result.stderr.decode("utf-8", "replace"))

    def test_top_below_one_is_a_usage_error(self):
        """Rust rejects the same command line with exit 2, not 1."""
        self.assert_exit(2, "similar", "کتاب", "--top", "0", "--model", str(MODEL))
        self.assert_exit(2, "similar", "کتاب", "--top", "-1", "--model", str(MODEL))

    def test_top_past_the_rust_usize_is_the_same_usage_error(self):
        """Python's int is unbounded, so this reached Rust and raised OverflowError."""
        self.assert_exit(
            2, "similar", "کتاب", "--top", "9" * 25, "--model", str(MODEL)
        )

    def test_a_bad_top_is_a_usage_error_even_with_no_model_cached(self):
        """The check ran after the model load, so its exit code depended on the cache.

        `--top 0` and `--top -1` exited 1 here (no model cached) and 2 in the Rust
        binary; only `9 * 25` happened to agree. The check also lived inside the
        `similar` branch, so every other subcommand accepted a bad value and exited 0.
        """
        missing = str(Path(tempfile.gettempdir()) / "rishe-no-such-model.vec")
        for top in ("0", "-1", "9" * 25):
            self.assert_exit(2, "similar", "کتاب", "--top", top, "--model", missing)
        for command in ("normalize", "tokenize", "lemmatize", "date", "mask"):
            with self.subTest(command=command):
                result = self.assert_exit(2, command, "x", "--top", "-1")
                self.assertEqual(result.stdout, b"")

    def test_an_empty_maskers_value_is_a_usage_error_everywhere(self):
        """The check lived in `mask`/`serve`, so `normalize --maskers ""` exited 0.

        An empty chain means "mask nothing": the text came back with every link and
        e-mail in the clear and the command still reported success.
        """
        for command in ("normalize", "tokenize", "lemmatize", "mask"):
            for value in ("", ","):
                with self.subTest(command=command, value=value):
                    self.assert_exit(2, command, "x", "--maskers", value)

    def test_an_abbreviated_hub_option_is_a_usage_error(self):
        """`allow_abbrev` is per parser, so the hub sub-parsers kept prefix matching.

        `hub pull --sha <digest> <url>` matched `--sha256` and opened a connection
        where the Rust binary refuses the command line before any I/O.
        """
        for args in (
            ("hub", "pull", "--forc", "not-a-model"),
            ("hub", "pull", "--sha", "0" * 64, "http://127.0.0.1:9/x.bin"),
            ("hub", "list", "--jsn"),
        ):
            with self.subTest(args=args[1:]):
                self.assert_exit(2, *args)

    def test_a_flag_value_in_one_word_is_a_usage_error(self):
        """argparse takes `--flag=value`; the Rust parser does not.

        `normalize x --top=3` and `mask x --maskers=url` exited 0 here and 2 there,
        and the code comment claimed Rust took the form too. A bare `--` is the same
        disagreement: argparse reads it as end-of-options and Rust as an unknown
        option.
        """
        for args in (
            ("normalize", "متن", "--top=3"),
            ("mask", "متن", "--maskers=url"),
            ("summarize", "متن", "--top=2"),
            ("normalize", "متن", "--"),
        ):
            with self.subTest(args=args[1:]):
                self.assert_exit(2, *args)
        # The two-word form still works, so the guard is not "no options".
        self.assert_exit(0, "normalize", "متن", "--top", "3")

    def test_unparseable_date_exits_1(self):
        self.assert_exit(1, "date", "این یک تاریخ نیست")

    def test_an_abbreviated_option_is_a_usage_error(self):
        """argparse matched prefixes (`--jso`, `--vers`); Rust requires the full name.

        `allow_abbrev` does not reach subparsers, so both the top parser and every
        subparser have to turn it off.
        """
        self.assert_exit(2, "--jso")
        self.assert_exit(2, "--vers")
        self.assert_exit(2, "normalize", "--jso", "سلام")
        self.assert_exit(2, "tokenize", "--jso", "سلام")

    def test_serve_rejects_the_options_the_rust_binary_rejects(self):
        """The injection loop skipped only `hub`, so serve accepted these and exited 0."""
        for option in (("--pack", "x"), ("--top", "3")):
            with self.subTest(option=option[0]):
                result = self.assert_exit(2, "serve", *option)
                self.assertEqual(result.stdout, b"")
        # `--mask-token` is a real serve option in the Rust binary.
        self.assert_exit(0, "serve", "--mask-token", "x")

    def test_a_closed_stdout_still_exits_zero(self):
        """A reader that closed the pipe made the shutdown flush exit 120.

        `docs/errors.md` documents only 0, 1 and 2, and `_end_serve` already fixed
        this for `serve`; the plain-text path kept the bad code. The guard used to
        sit in `if __name__ == "__main__"`, so it only covered `-m rishe.cli` and
        the three real entry points (`-m rishe`, the console script, and `-h`,
        which raises SystemExit from argparse) still exited 120.
        """
        entry_points = (
            [sys.executable, "-m", "rishe"],
            [sys.executable, "-m", "rishe.cli"],
            [sys.executable, "-c", "from rishe.cli import main; raise SystemExit(main())"],
        )
        for entry in entry_points:
            for command in (["normalize", "سلام"], ["--version"], ["-h"]):
                with self.subTest(entry=entry[-1], command=command):
                    process = subprocess.Popen(
                        [*entry, *command],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                    process.stdout.close()
                    self.assertEqual(process.wait(), 0)

    def test_missing_pack_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "missing-pack"
            self.assert_exit(1, "pos", "سلام", "--pack", str(missing))

    def test_serve_startup_failure_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "nope.vec"
            self.assert_exit(1, "serve", "--model", str(missing))

    def test_hub_verify_missing_model_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            self.assert_exit(
                1,
                "hub",
                "verify",
                "rishe-embed-fa-300-v2",
                env={"RISHE_HOME": root},
            )

    def test_hub_unknown_name_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            self.assert_exit(
                1, "hub", "path", "not-a-model", env={"RISHE_HOME": root}
            )

    def test_hub_pull_unknown_name_exits_1(self):
        with tempfile.TemporaryDirectory() as root:
            self.assert_exit(
                1, "hub", "pull", "not-a-model", env={"RISHE_HOME": root}
            )

    def test_hub_unlock_reports_no_lock(self):
        """An interrupted pull left a lock that refused retries for an hour."""
        with tempfile.TemporaryDirectory() as root:
            env = {"RISHE_HOME": root}
            result = self.run_cli("hub", "unlock", "pos-compact", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), b"no lock")
            lock = Path(root) / "models" / "pos-compact.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_bytes(b"1234 0")
            # Old: a killed process stopped refreshing it. A fresh lock means the
            # download is still running, and `unlock` refuses that one.
            old = time.time() - 3600
            os.utime(lock, (old, old))
            result = self.run_cli("hub", "unlock", "pos-compact", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), b"unlocked")
            self.assertFalse(lock.exists())

    def test_hub_unlock_refuses_a_live_lock(self):
        """Deleting a live lock let a second process append to the same `.part`."""
        with tempfile.TemporaryDirectory() as root:
            env = {"RISHE_HOME": root}
            lock = Path(root) / "models" / "pos-compact.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            lock.write_bytes(f"1234 {time.time_ns()}".encode())
            result = self.run_cli("hub", "unlock", "pos-compact", env=env)
            self.assert_exit(1, "hub", "unlock", "pos-compact", env=env)
            self.assertIn(b"is running", result.stderr)
            self.assertTrue(lock.is_file(), "the live lock was deleted")

    def test_hub_list_rejects_an_extra_word_like_the_rust_binary(self):
        """`hub list extra` used to be accepted here and rejected there."""
        with tempfile.TemporaryDirectory() as root:
            self.assert_exit(2, "hub", "list", "extra", env={"RISHE_HOME": root})

    def test_hub_list_calls_a_corrupt_file_corrupt(self):
        """`cached` is a claim about the file, so it is checked against the digest.

        The Rust binary reported `corrupt`; this reported `cached`, so one cache
        read differently depending on which binary asked.
        """
        with tempfile.TemporaryDirectory() as root:
            models = Path(root) / "models"
            models.mkdir()
            (models / "rishe-embed-fa-300-v2.rvec").write_bytes(b"junk")
            result = self.assert_exit(0, "hub", "list", env={"RISHE_HOME": root})
        status = {
            line.split("\t")[0]: line.split("\t")[1]
            for line in result.stdout.decode("utf-8", "replace").splitlines()
            if len(line.split("\t")) >= 2
        }
        self.assertEqual(status["rishe-embed-fa-300-v2"], "corrupt")

    def test_hub_pull_refuses_a_pin_for_a_task_pack(self):
        # A pack is verified against the registry manifest, so a caller digest has
        # nothing to apply to; ignoring it read as a pin that never happened.
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rishe.cli",
                    "hub",
                    "pull",
                    "pos-compact",
                    "--sha256",
                    "0" * 64,
                ],
                capture_output=True,
                check=False,
                env={**os.environ, "RISHE_HOME": root},
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"task packs do not accept", result.stderr)

    def test_serve_does_not_report_request_errors_as_exit_codes(self):
        request = json.dumps({"command": "nope"}).encode("utf-8") + b"\n"
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "serve"],
            input=request,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        self.assertFalse(json.loads(result.stdout.decode("utf-8"))["ok"])

    def test_depparse_without_pack_exits_1(self):
        result = self.assert_exit(1, "depparse", "سلام")
        self.assertIn(
            "depparse needs --pack", result.stderr.decode("utf-8", "replace")
        )

    def test_depparse_pack_without_value_exits_2(self):
        self.assert_exit(2, "depparse", "سلام", "--pack")


class ServeProtocolTest(unittest.TestCase):
    """`rishe serve` speaks protocol 1 (docs/serve-schema.md)."""

    def serve(self, *lines, options=()):
        payload = "".join(f"{line}\n" for line in lines).encode("utf-8")
        return subprocess.run(
            [sys.executable, "-m", "rishe.cli", "serve", *options],
            input=payload,
            capture_output=True,
            check=False,
        )

    def serve_one(self, request, *options):
        result = self.serve(request, options=options)
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        responses = result.stdout.decode("utf-8").splitlines()
        self.assertEqual(len(responses), 1, responses)
        return json.loads(responses[0])

    def test_mask_request_accepts_the_legacy_stages_field(self):
        # docs/serve-schema.md: protocol 1 still accepts "stages" for 0.x clients.
        response = self.serve_one(
            '{"command":"mask","text":"info@a.co","stages":["email"]}'
        )
        self.assertEqual(response, {"ok": True, "result": "<EMAIL>"})

    def cli_version(self):
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "--version"],
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        return result.stdout.decode("utf-8").split()[-1]

    def test_version_handshake_shape(self):
        response = self.serve_one('{"command":"version"}')
        self.assertEqual(
            response,
            {
                "ok": True,
                "result": {
                    "name": "rishe",
                    "protocol": 1,
                    "version": self.cli_version(),
                },
            },
        )

    def test_date_command_matches_the_cli_payload(self):
        response = self.serve_one('{"command":"date","text":"1402/05/12"}')
        self.assertEqual(
            response,
            {
                "ok": True,
                "result": {
                    "jalali": {"year": 1402, "month": 5, "day": 12},
                    "gregorian": {"year": 2023, "month": 8, "day": 3},
                    "iso": "2023-08-03",
                },
            },
        )

    def test_date_command_failure_is_an_error_envelope(self):
        response = self.serve_one('{"command":"date","text":"not a date"}')
        self.assertFalse(response["ok"])
        self.assertNotIn("result", response)
        self.assertIn("cannot parse", response["error"])

    def test_similarity_without_b_is_an_error_envelope(self):
        response = self.serve_one(
            '{"command":"similarity","a":"کتاب"}', "--model", str(MODEL)
        )
        self.assertFalse(response["ok"])
        self.assertNotIn("result", response)
        self.assertEqual(response["error"], "similarity needs `a` and `b`")

    def test_non_string_text_is_treated_as_absent(self):
        response = self.serve_one('{"command":"tokenize","text":5}')
        self.assertEqual(response, {"ok": True, "result": []})

    def test_serve_accepts_comma_separated_maskers(self):
        for value in ("url,email", "email"):
            with self.subTest(maskers=value):
                response = self.serve_one(
                    '{"command":"mask","text":"info@a.co"}', "--maskers", value
                )
                self.assertEqual(response, {"ok": True, "result": "<EMAIL>"})

    def test_serve_accumulates_repeated_maskers_flags(self):
        # `nargs="+"` with `default=list(DEFAULT_MASKERS)` made a repeat overwrite
        # the earlier flag, so `--maskers url --maskers email` left URLs in the
        # clear while the comma form masked both.
        response = self.serve_one(
            '{"command":"mask","text":"x https://a.b y info@a.co z"}',
            "--maskers", "url", "--maskers", "email",
        )
        self.assertEqual(response, {"ok": True, "result": "x <URL> y <EMAIL> z"})

    def test_an_empty_maskers_list_is_a_usage_error(self):
        # An empty chain reads as "mask nothing", so the text came back with every
        # link and e-mail in the clear and the command still exited 0. The Rust
        # binary already refused it.
        def run(*argv):
            return subprocess.run(
                [sys.executable, "-m", "rishe.cli", *argv],
                input=b"",
                capture_output=True,
                check=False,
            )

        for value in ("", ","):
            with self.subTest(maskers=value):
                masked = run("mask", "x https://a.b y", "--maskers", value)
                self.assertEqual(masked.returncode, 2, masked.stdout)
                self.assertEqual(masked.stdout, b"")
                self.assertIn(b"--maskers needs a value", masked.stderr)
                served = run("serve", "--maskers", value)
                self.assertEqual(served.returncode, 2, served.stdout)
                self.assertIn(b"--maskers needs a value", served.stderr)

    def test_rejects_an_oversized_line_and_keeps_serving(self):
        # An unbounded line read grows its buffer until it finds a newline, so a
        # client that never sends one grows the server without bound. The
        # oversized line gets the error envelope, its remainder is discarded, and
        # the next real request is still served (docs/serve-schema.md).
        request = (
            b"x" * ((1 << 20) + 1)
            + b"\n"
            + '{"command":"tokenize","text":"کتاب خوب است"}\n'.encode("utf-8")
        )
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "serve"],
            input=request,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        responses = result.stdout.decode("utf-8").splitlines()
        self.assertEqual(len(responses), 2, responses)
        first = json.loads(responses[0])
        self.assertFalse(first["ok"])
        self.assertIn("too long", first["error"])
        second = json.loads(responses[1])
        self.assertTrue(second["ok"])
        self.assertEqual(second["result"], ["کتاب", "خوب", "است"])

    def test_non_utf8_line_is_answered_and_the_server_keeps_going(self):
        request = b"\xff\xfe\n" + b'{"command":"version"}\n'
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "serve"],
            input=request,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        responses = result.stdout.decode("utf-8").splitlines()
        self.assertEqual(len(responses), 2, responses)
        first = json.loads(responses[0])
        self.assertFalse(first["ok"])
        self.assertIn("UTF-8", first["error"])
        second = json.loads(responses[1])
        self.assertTrue(second["ok"])
        self.assertEqual(second["result"]["protocol"], 1)

    def test_lone_surrogate_line_is_answered_and_the_server_keeps_going(self):
        # A client can send a lone surrogate escape; echoing it back used to raise
        # UnicodeEncodeError outside the handler and kill the loop with no reply.
        request = b'{"command":"\\ud800"}\n{"command":"version"}\n'
        result = subprocess.run(
            [sys.executable, "-m", "rishe.cli", "serve"],
            input=request,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        responses = result.stdout.decode("utf-8").splitlines()
        self.assertEqual(len(responses), 2, responses)
        self.assertFalse(json.loads(responses[0])["ok"])
        self.assertTrue(json.loads(responses[1])["ok"])

    def test_errors_and_blank_lines_keep_the_stream_in_sync(self):
        result = self.serve(
            '{"command":"nope"}',
            "",
            '{"command":"version"}',
            "not json",
            '{"command":"tokenize","text":"سلام"}',
        )
        self.assertEqual(
            result.returncode, 0, result.stderr.decode("utf-8", "replace")
        )
        responses = [
            json.loads(line) for line in result.stdout.decode("utf-8").splitlines()
        ]
        self.assertEqual(len(responses), 4)
        self.assertFalse(responses[0]["ok"])
        self.assertEqual(responses[1]["result"]["protocol"], 1)
        self.assertFalse(responses[2]["ok"])
        self.assertEqual(responses[3], {"ok": True, "result": ["سلام"]})


if __name__ == "__main__":
    unittest.main()
