"""Mechanical checks for ``docs/API_CONVENTIONS.md``.

Each set below is the *complete* list of current violations of one rule. Fixing
a violation means deleting it from the set, so the allowlists can only shrink.
"""

import re
import unittest
from pathlib import Path

STUB = Path(__file__).resolve().parents[1] / "rishe" / "_core.pyi"
SURFACE = Path(__file__).resolve().parents[2] / "docs" / "api-surface.txt"

BANNED_SUFFIXES = ("_with", "_full", "_stages", "_char_spans")
# Rule 1: no sibling methods that differ only by an option bundle.
# Empty since 1.0.0 removed the deprecated aliases; the set may not grow.
SUFFIX_VIOLATIONS = set()

# The same rule on the Rust side. These four predate 1.0.0 and are part of the
# frozen surface, so removing them needs 2.0.0; the set is recorded here so the
# rule is enforced on both languages instead of only on the Python stub.
# `ProcessOptions::from_stages_checked` ends in `_checked`, so it is not a
# suffix match; it is listed in the doc as a fifth odd name.
RUST_SUFFIX_VIOLATIONS = {
    "fn lib::Pipeline::normalize_with",
    "fn lib::Pipeline::process_with",
    "fn lib::Pipeline::tokenize_char_spans",
    "fn lib::ProcessOptions::from_stages",
}

# Rule 3: one name for "how many". Empty since 0.11.0 renamed the parameters;
# keep the mechanism so a new violation fails the build.
COUNT_PARAMETER_VIOLATIONS = set()

# Rule 4: every result class exposes ``label``. Empty since 0.11.0 added it to
# all three result types; the mechanism stays so a regression fails the build.
LABEL_VIOLATIONS = set()

# Rule 2: batch calls end with ``_batch`` unless the name is a plural noun.
BATCH_EXCEPTIONS = {"sentence_vectors"}
# ``pipe`` was the deprecated alias of ``process_batch``, removed in 1.0.0.
BATCH_VIOLATIONS = set()

RESULT_CLASSES = ("TaggedToken", "Entity", "Dependency")


def parse_stub():
    """Return ``(owner, name, signature)`` for every stub entry, flattened."""
    text = re.sub(r"\s+", " ", STUB.read_text(encoding="utf-8"))
    owners = [(match.start(), match.group(1)) for match in re.finditer(r"class (\w+)", text)]
    entries = []
    for match in re.finditer(r"def (\w+)\(([^)]*)\)", text):
        owner = None
        for position, name in owners:
            if position < match.start():
                owner = name
            else:
                break
        entries.append((owner, match.group(1), match.group(2)))
    return entries


class SurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = parse_stub()

    def test_stub_is_parsed(self):
        self.assertGreater(len(self.entries), 50)

    def test_stub_holds_no_control_bytes(self):
        # A form-feed byte once stood where the `f` of `format_persian` belonged,
        # so the stub rendered as `:meth:ormat_persian` in every editor. Read the
        # bytes, not the decoded text: a control char survives utf-8 decoding.
        raw = STUB.read_bytes()
        bad = [(offset, byte) for offset, byte in enumerate(raw) if byte < 0x20 and byte not in (0x0A, 0x0D)]
        self.assertEqual(bad, [], f"control bytes in {STUB.name}: {bad[:5]}")
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "stub starts with a BOM")

    def test_no_retired_suffixes(self):
        found = {name for _, name, _ in self.entries if name.endswith(BANNED_SUFFIXES)}
        self.assertEqual(
            found,
            SUFFIX_VIOLATIONS,
            f"new={sorted(found - SUFFIX_VIOLATIONS)} "
            f"fixed={sorted(SUFFIX_VIOLATIONS - found)}",
        )

    def test_no_retired_rust_suffixes(self):
        # `API_CONVENTIONS.md` says the rule is enforced for Rust too, but only
        # the Python stub was ever scanned, so five banned names sat in the
        # frozen snapshot unnoticed.
        rust = SURFACE.read_text(encoding="utf-8").splitlines()
        found = {line for line in rust if line.startswith(("fn ", "struct ", "enum ")) and line.endswith(BANNED_SUFFIXES)}
        self.assertEqual(
            found,
            RUST_SUFFIX_VIOLATIONS,
            f"new={sorted(found - RUST_SUFFIX_VIOLATIONS)} "
            f"fixed={sorted(RUST_SUFFIX_VIOLATIONS - found)}",
        )

    def test_count_parameters_are_named_n(self):
        found = set()
        for _, name, signature in self.entries:
            for parameter in re.findall(r"\b(top_n|max)\b", signature):
                found.add(f"{name}:{parameter}")
        self.assertEqual(
            found,
            COUNT_PARAMETER_VIOLATIONS,
            f"new={sorted(found - COUNT_PARAMETER_VIOLATIONS)} "
            f"fixed={sorted(COUNT_PARAMETER_VIOLATIONS - found)}",
        )

    def test_result_classes_expose_label(self):
        methods = {}
        for owner, name, _ in self.entries:
            methods.setdefault(owner, set()).add(name)
        found = set()
        for result in RESULT_CLASSES:
            names = methods.get(result, set())
            if "label" in names:
                continue
            for alias in ("tag", "relation"):
                if alias in names:
                    found.add(f"{result}.{alias}")
        self.assertEqual(
            found,
            LABEL_VIOLATIONS,
            f"new={sorted(found - LABEL_VIOLATIONS)} "
            f"fixed={sorted(LABEL_VIOLATIONS - found)}",
        )

    def test_batch_methods_use_the_batch_suffix(self):
        found = {
            name
            for _, name, signature in self.entries
            if re.search(r"\btexts\b", signature)
            and not name.endswith("_batch")
            and name not in BATCH_EXCEPTIONS
        }
        self.assertEqual(
            found,
            BATCH_VIOLATIONS,
            f"new={sorted(found - BATCH_VIOLATIONS)} "
            f"fixed={sorted(BATCH_VIOLATIONS - found)}",
        )


class VersionTest(unittest.TestCase):
    """`__version__` must match Cargo.toml, since it is baked in at build time."""

    CARGO = Path(__file__).resolve().parents[2] / "Cargo.toml"

    def manifest_version(self):
        text = self.CARGO.read_text(encoding="utf-8")
        match = re.search(r'^version = "([^"]+)"', text, re.MULTILINE)
        self.assertIsNotNone(match, "Cargo.toml has no version")
        return match.group(1)

    def test_version_matches_the_crate_manifest(self):
        # A stale extension reports the version it was compiled from, so this
        # catches a rebuilt Cargo.toml paired with an old `_core.pyd`.
        import rishe

        self.assertEqual(rishe.__version__, self.manifest_version())

    def test_version_is_exported(self):
        import rishe

        self.assertIn("__version__", rishe.__all__)
        self.assertIsInstance(rishe.__version__, str)
        self.assertRegex(rishe.__version__, r"^\d+\.\d+\.\d+")


class StubMatchesExtensionTest(unittest.TestCase):
    """The stub is hand-written; check every signature in it against ``_core``."""

    def test_signatures(self):
        import ast
        import inspect

        from rishe import _core

        def stub_params(node):
            args = node.args.posonlyargs + node.args.args
            defaults = [None] * (len(args) - len(node.args.defaults)) + node.args.defaults
            return [
                (a.arg, None if d is None else ast.literal_eval(d))
                for a, d in zip(args, defaults)
                if a.arg != "self"
            ]

        def real_params(obj):
            return [
                (p.name, None if p.default is p.empty else p.default)
                for p in inspect.signature(obj).parameters.values()
                if p.name != "self"
            ]

        checked = 0
        for cls in ast.parse(STUB.read_text(encoding="utf-8")).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            real_cls = getattr(_core, cls.name)
            for fn in cls.body:
                if not isinstance(fn, ast.FunctionDef) or any(
                    isinstance(d, ast.Name) and d.id in ("property", "staticmethod")
                    for d in fn.decorator_list
                ):
                    continue
                if fn.name == "__init__":
                    real = real_cls
                elif fn.name.startswith("__"):
                    continue  # slots like __eq__ only report (*args, **kwargs)
                else:
                    real = getattr(real_cls, fn.name)
                try:
                    expected = real_params(real)
                except ValueError:
                    # Python 3.9 cannot read a compiled class's constructor
                    # signature; 3.10+ checks it.
                    continue
                with self.subTest(f"{cls.name}.{fn.name}"):
                    self.assertEqual(stub_params(fn), expected)
                checked += 1
        self.assertGreater(checked, 30)


if __name__ == "__main__":
    unittest.main()
