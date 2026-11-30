"""Generate `python/rishe/_hub_registry.py` from the tables in `src/hub.rs`.

Run from anywhere: ``python scripts/gen_hub_registry.py``. ``--check`` exits 1 when
the generated file is stale instead of rewriting it.

The registry used to be written twice by hand and held together by a test that
re-parsed the Rust source with regexes, so any harmless reformat of `hub.rs` broke
the test. The Rust tables are the source of truth -- the binary is what most users
run -- so the Python side is generated from them instead of mirrored.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUST = ROOT / "src" / "hub.rs"
OUT = ROOT / "python" / "rishe" / "_hub_registry.py"


def _block(text: str, name: str) -> str:
    return re.search(rf"const {name}: [^=]+= &\[(.*?)\];", text, re.S).group(1)


def _strings(text: str) -> list:
    return re.findall(r'"([^"]*)"', text)


def render(rust: str) -> str:
    models = re.findall(
        r'\(\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*([0-9_]+),?\s*\)',
        _block(rust, "MODELS"),
        re.S,
    )
    packs = _strings(_block(rust, "PACKS"))
    standalone = _strings(_block(rust, "STANDALONE_PACKS"))
    base = re.search(r'const PACK_BASE: &str = "([^"]*)"', rust).group(1)
    manifest = re.search(r'const PACK_MANIFEST_SHA256: &str =\s*"([^"]*)"', rust).group(1)
    required = _strings(
        re.search(r"const PACK_REQUIRED: \[&str; \d+\] = \[(.*?)\];", rust, re.S).group(1)
    )
    schema = re.search(r"const MANIFEST_SCHEMA: u64 = (\d+);", rust).group(1)

    lines = [
        '"""The hub registry, generated from `src/hub.rs`. Do not edit by hand.',
        "",
        "Regenerate with `scripts/gen_hub_registry.py` after changing a Rust table;",
        "`python/tests/test_hub_registry.py` fails when this file is stale.",
        '"""',
        "",
        "# (name, url, sha256, filename, size)",
        "MODELS = (",
    ]
    for name, url, sha, filename, size in models:
        lines.append(f'    ("{name}", "{url}", "{sha}", "{filename}", {int(size.replace("_", ""))}),')
    lines += [
        ")",
        "",
        "# (name, task)",
        "PACKS = (",
    ]
    for index in range(0, len(packs), 2):
        lines.append(f'    ("{packs[index]}", "{packs[index + 1]}"),')
    lines += [
        ")",
        "",
        "# (name, task, base URL, manifest sha256)",
        "STANDALONE_PACKS = (",
    ]
    for index in range(0, len(standalone), 4):
        chunk = standalone[index : index + 4]
        lines.append('    ("' + '", "'.join(chunk) + '"),')
    lines += [
        ")",
        "",
        f'PACK_BASE = "{base}"',
        f'PACK_MANIFEST_SHA256 = "{manifest}"',
        "PACK_REQUIRED = (" + ", ".join(f'"{name}"' for name in required) + ("," if len(required) == 1 else "") + ")",
        f"MANIFEST_SCHEMA = {schema}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list) -> int:
    generated = render(RUST.read_text(encoding="utf-8"))
    if "--check" in argv:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != generated:
            print(f"{OUT.relative_to(ROOT)} is stale; run scripts/gen_hub_registry.py")
            return 1
        print(f"{OUT.relative_to(ROOT)}: up to date")
        return 0
    OUT.write_text(generated, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
