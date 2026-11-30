"""Command-line interface for Rishe."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Union

from . import Embeddings, ModelPack, Pipeline, __version__, hub, parse_date
from .api import DEFAULT_MASKERS

# Longest request line ``serve`` accepts, matching `MAX_LINE` in src/bin/rishe.rs.
_MAX_SERVE_LINE = 1 << 20


def _configure_stdio() -> None:
    """Emit and read UTF-8 regardless of the console code page."""
    # `utf-8-sig` drops a leading byte-order mark, which otherwise becomes part
    # of the first word and breaks every parse. `strict` matches the Rust binary:
    # an invalid byte is one error line and exit 1, not silent replacement text.
    reconfigure = getattr(sys.stdin, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8-sig")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # A reply can carry a lone surrogate the client sent; escaping it
            # keeps one bad line from aborting the whole serve loop.
            # `newline=""` stops Python from writing `\r\n` on Windows, which
            # made `rishe hub list` differ between the two binaries byte for byte.
            reconfigure(encoding="utf-8", errors="backslashreplace", newline="")


def _version() -> str:
    """Return the installed package version."""
    return __version__


def main(argv: Optional[List[str]] = None) -> int:
    """Run the CLI and return the process exit status.

    The statuses match the Rust binary; see ``docs/errors.md`` for the contract:
    ``0`` for success (including ``--help`` and ``--version``), ``2`` for usage
    errors that argparse rejects (unknown command, unknown or missing option
    value, wrong argument count), and ``1`` for every failure after a valid
    command line (missing/corrupt input, out-of-vocabulary word, pack or model
    load failure, network/cache error, ``serve`` startup failure).

    The flush and the broken-pipe guard live here rather than in the
    ``__main__`` block: the installed console script and ``python -m rishe``
    call this function directly, so a guard next to ``python -m rishe.cli``
    covered the one entry point nobody uses and the other three exited 120 with
    a shutdown traceback (`| head`). Windows reports a dead pipe as
    OSError(22), not BrokenPipeError.
    """
    try:
        try:
            code = _run(argv)
        except SystemExit as exit_:  # argparse raises this for -h/--version
            code = exit_.code if isinstance(exit_.code, int) else 0
        # Flush here: the flush at interpreter shutdown is what exits 120.
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        _discard_stdout()
        return 0
    return code


def _run(argv: Optional[List[str]] = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        prog="rishe",
        description="Fast Persian NLP and morphology.",
        epilog="What the version number means: https://github.com/MahdiAlikhah/rishe/blob/main/docs/STABILITY.md",
        # Rust's parser matches option names exactly, so `--jso` and `--vers`
        # exited 2 there and 0 here. `--flag=value` stays, which Rust also takes.
        allow_abbrev=False,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {_version()}",
        help="show the version and exit",
    )
    subparsers = parser.add_subparsers(dest="command")

    for name, description in (
        ("normalize", "Normalize Persian text."),
        ("tokenize", "Tokenize Persian text."),
        ("lemmatize", "Lemmatize Persian text."),
    ):
        command = subparsers.add_parser(name, help=description)
        command.add_argument("text", nargs="*", help="text; reads stdin when omitted")
        command.add_argument("--json", action="store_true", help="emit JSON")

    mask = subparsers.add_parser("mask", help="Mask or remove sensitive tokens.")
    mask.add_argument("text", nargs="*", help="text; reads stdin when omitted")
    mask.add_argument(
        "--maskers",
        dest="maskers",
        # One value per flag, not `nargs="+"`: a greedy flag swallowed the
        # positional text (`rishe mask --maskers url "متن"` failed).
        action="append",
        # `None`, not the default list: this flag chooses the chain, so it has to
        # replace the defaults. Appending to them meant `--maskers stopwords` also
        # masked URLs and emails, unlike the Rust binary.
        default=None,
        help="maskers to apply, in order (repeat the flag or use commas)",
    )
    mask.add_argument("--mask-token", default=None, help="override every mask default")
    mask.add_argument("--json", action="store_true", help="emit JSON")

    date = subparsers.add_parser("date", help="Parse a Jalali date into Gregorian ISO.")
    date.add_argument("text", nargs="*", help="text; reads stdin when omitted")
    date.add_argument("--json", action="store_true", help="emit JSON")

    depparse = subparsers.add_parser(
        "depparse", help="Dependency parsing with a model pack."
    )
    depparse.add_argument("text", nargs="*", help="text; reads stdin when omitted")
    depparse.add_argument(
        "--pack", default=None, help="depparse pack directory (required at run time)"
    )
    depparse.add_argument("--json", action="store_true", help="emit JSON")

    for name, description in (
        ("pos", "Part-of-speech tagging with a model pack."),
        ("ner", "Named-entity recognition with a model pack."),
        ("ezafe", "Ezafe tagging with a model pack."),
    ):
        command = subparsers.add_parser(name, help=description)
        command.add_argument("text", nargs="*", help="text; reads stdin when omitted")
        command.add_argument("--pack", default=None, help="pack directory (required at run time)")
        command.add_argument("--json", action="store_true", help="emit JSON")

    score = subparsers.add_parser(
        "score", help="Cross-encoder relevance logit for a query/passage pair."
    )
    # A tuple metavar would read nicer ("query passage"), but argparse before
    # 3.12 joins required-action names with `', '.join(...)` and raises
    # TypeError on a tuple, so a wrong count crashed instead of exiting 2.
    # `nargs=2` repeats any string metavar, so the order is spelled out here.
    score.add_argument("text", nargs=2, metavar="text", help="query then passage")
    score.add_argument("--pack", default=None, help="reranker pack directory (required)")
    score.add_argument("--json", action="store_true", help="emit JSON")

    serve = subparsers.add_parser("serve", help="JSON-lines server on stdin/stdout.")
    serve.add_argument(
        "--maskers",
        dest="maskers",
        # Same shape as `mask`: one value per flag, `None` meaning "the defaults".
        # `nargs="+"` with `default=list(DEFAULT_MASKERS)` meant a repeat overwrote
        # the earlier flag, so `--maskers url --maskers email` left URLs unmasked.
        action="append",
        default=None,
    )
    serve.add_argument("--mask-token", default=None)
    serve.add_argument("--pos-pack", default=None)
    serve.add_argument("--ner-pack", default=None)
    serve.add_argument("--ezafe-pack", default=None)
    serve.add_argument("--depparse-pack", default=None)
    serve.add_argument("--model", default=None, help="embedding .vec path or hub model name")

    embed = subparsers.add_parser("embed", help="Mean embedding vector for text.")
    embed.add_argument("text", nargs="*", help="text; reads stdin when omitted")
    embed.add_argument("--model", default=None, help=".vec path or hub model name")
    embed.add_argument("--json", action="store_true", help="emit JSON")

    similar = subparsers.add_parser("similar", help="Nearest words to a word.")
    similar.add_argument("word")
    similar.add_argument("--top", type=int, default=5, help="neighbour count")
    similar.add_argument("--model", default=None, help=".vec path or hub model name")
    similar.add_argument("--json", action="store_true", help="emit JSON")

    similarity = subparsers.add_parser(
        "similarity", help="Cosine similarity between two words."
    )
    similarity.add_argument("first")
    similarity.add_argument("second")
    similarity.add_argument("--model", default=None, help=".vec path or hub model name")
    similarity.add_argument("--json", action="store_true", help="emit JSON")

    hub_parser = subparsers.add_parser("hub", help="Download and cache models.")
    hub_commands = hub_parser.add_subparsers(dest="hub_command", required=True)
    # `allow_abbrev` is per parser and is not inherited, so the loop below never
    # reached the hub sub-parsers: `hub pull --forc x` matched `--force`, and
    # `hub pull --sha <digest> <url>` matched `--sha256` and opened a connection
    # where the Rust binary refuses the command line before any I/O.
    hub_parser.allow_abbrev = False
    hub_pull = hub_commands.add_parser("pull", help="Download a model into the cache.")
    hub_pull.add_argument("name", help="model name or a URL with --sha256")
    hub_pull.add_argument("--sha256", default=None, help="required for custom URLs")
    hub_pull.add_argument("--force", action="store_true", help="re-download")
    hub_commands.add_parser("list", help="List known models and cache status.")
    hub_info = hub_commands.add_parser("info", help="Show cache information.")
    hub_info.add_argument("name")
    hub_path = hub_commands.add_parser("path", help="Print a cached model path.")
    hub_path.add_argument("name")
    hub_remove = hub_commands.add_parser("remove", help="Remove a cached model or pack.")
    hub_remove.add_argument("name")
    hub_verify = hub_commands.add_parser("verify", help="Verify cached checksums.")
    hub_verify.add_argument("name")
    hub_unlock = hub_commands.add_parser(
        "unlock", help="Clear a download lock left by a killed pull."
    )
    hub_unlock.add_argument("name")
    for hub_subparser in hub_commands.choices.values():
        hub_subparser.allow_abbrev = False

    # The Rust binary parses every flag in one loop, so `normalize "…" --pack x`
    # exits 0 there and exited 2 here with "unrecognized arguments". docs/errors.md
    # promises both binaries return the same statuses. Give each subcommand the
    # flags it does not declare, so flag placement never changes the exit code.
    # SUPPRESS keeps them out of `--help`, where they would advertise an option
    # with no effect. `hub` is skipped: the Rust binary dispatches it before its
    # option loop, so rust rejects these flags there too.
    for name, subparser in subparsers.choices.items():
        # `allow_abbrev` is not inherited by subparsers, so `normalize --jso`
        # still matched `--json` and exited 0 where Rust exits 2.
        subparser.allow_abbrev = False
        # `hub` dispatches before its option loop in Rust, and `serve` rejects
        # every one of these flags there too, so injecting them made
        # `serve --pack x` exit 0 here and 2 in Rust.
        if name in ("hub", "serve"):
            continue
        declared = {
            option for action in subparser._actions for option in action.option_strings
        }
        for flag, kwargs in (
            ("--pack", {}),
            ("--mask-token", {}),
            ("--model", {}),
            ("--top", {"type": int}),
            ("--maskers", {"action": "append"}),
        ):
            if flag not in declared:
                subparser.add_argument(
                    flag, default=argparse.SUPPRESS, help=argparse.SUPPRESS, **kwargs
                )
    # argparse takes `--flag=value` and treats `--` as end-of-options; the Rust
    # parser does neither, so `normalize x --top=3` exited 0 here and 2 there.
    # Rust's rule is the simpler one to state (an argument starting with `-` is an
    # option or an error), so it is the one both binaries follow.
    words = sys.argv[1:] if argv is None else list(argv)
    for word in words:
        if word == "--":
            print("unknown option: --", file=sys.stderr)
            return 2
        if word.startswith("--") and "=" in word:
            print(f"unknown option: {word}", file=sys.stderr)
            return 2
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    # Both flags are injected into every subcommand so that flag placement never
    # changes the status, so both checks run once here instead of inside `mask`,
    # `serve` and `similar`. Checking them in only three branches meant
    # `normalize x --top -1` and `tokenize x --maskers ""` exited 0 and printed
    # normal output while the Rust binary exited 2.
    if getattr(args, "top", None) is not None and (
        args.top < 1 or args.top > 2**64 - 1
    ):
        # Rust parses `--top` as a `usize`, so a value past `u64::MAX` is the same
        # usage error there; here the int is unbounded.
        print("--top must be a positive integer", file=sys.stderr)
        return 2
    maskers = _maskers(args)
    if maskers is not None and not maskers:
        # An empty value (`--maskers ""` or `","`) flattened to `[]`, which the
        # engine reads as "mask nothing": the text came back with every link and
        # e-mail in the clear and the command still exited 0.
        print("--maskers needs a value", file=sys.stderr)
        return 2

    if args.command == "hub":
        return _hub(args)
    if args.command == "date":
        return _date(args)
    if args.command == "depparse":
        return _depparse(args)
    if args.command in ("pos", "ner", "ezafe"):
        return _pack(args)
    if args.command == "score":
        return _score(args)

    if args.command in ("embed", "similar", "similarity"):
        return _embedding(args)

    if args.command == "serve":
        packs = {
            f"{task}_pack": getattr(args, f"{task}_pack")
            for task in ("pos", "ner", "ezafe", "depparse")
            if getattr(args, f"{task}_pack")
        }
        try:
            pipe = Pipeline(**packs)
            embeddings = _load_embeddings(args.model) if args.model else None
        except (OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr)
            return 1
        # `--maskers` chooses the chain, so it replaces the defaults.
        if maskers is None:
            maskers = list(DEFAULT_MASKERS)
        return _serve(pipe, maskers, args.mask_token, embeddings)

    pipe = Pipeline()

    try:
        text = _read_text(args.text)
        if args.command == "normalize":
            result = pipe.normalize(text)
        elif args.command == "tokenize":
            result = pipe.tokenize(text)
        elif args.command == "lemmatize":
            result = pipe(text).lemmas
        elif args.command == "mask":
            if maskers is None:
                maskers = list(DEFAULT_MASKERS)
            result = pipe.mask(text, maskers, args.mask_token)
        else:
            # Unreachable: the required subparser rejects unknown commands with
            # SystemExit(2). Kept as a usage-error guard should the dispatch and
            # the parser ever drift apart.
            parser.error(f"unknown command: {args.command}")
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    elif isinstance(result, str):
        print(result)
    else:
        print(" ".join(result))
    return 0


def _tag_rows(items, task):
    key = "label" if task == "ner" else "tag"
    return [
        {
            "text": item.text,
            key: getattr(item, key),
            "start": item.start,
            "end": item.end,
        }
        for item in items
    ]


def _date_payload(text: str) -> dict:
    """Return the Jalali/gregorian/ISO payload shared by the CLI and ``serve``.

    Raises ``ValueError`` when the text holds no usable Jalali date, so both
    entry points report the failure instead of drifting apart.
    """
    date = parse_date(text)
    if date is None:
        raise ValueError(f"cannot parse a Jalali date from {text!r}")
    gregorian = date.to_gregorian()
    iso = date.iso
    if iso is None or gregorian is None:
        raise ValueError(f"invalid Jalali date: {date!r}")
    return {
        "jalali": {
            "year": date.year,
            "month": date.month,
            "day": date.day,
        },
        "gregorian": {
            "year": gregorian[0],
            "month": gregorian[1],
            "day": gregorian[2],
        },
        "iso": iso,
    }


def _date(args) -> int:
    try:
        payload = _date_payload(_read_text(args.text))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(payload["iso"])
    return 0


def _depparse(args) -> int:
    if not args.pack:
        print("depparse needs --pack <dir>", file=sys.stderr)
        return 1
    try:
        pipe = Pipeline(depparse_pack=args.pack)
        items = pipe.depparse(_read_text(args.text))
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.json:
        rows = [
            {
                "text": item.text,
                "head": item.head,
                "relation": item.relation,
                "start": item.start,
                "end": item.end,
            }
            for item in items
        ]
        print(json.dumps(rows, ensure_ascii=False))
    else:
        for item in items:
            head = "-" if item.head is None else str(item.head)
            print(f"{item.text}\t{head}\t{item.relation}")
    return 0


def _pack(args) -> int:
    task = args.command
    # One rule for every pack command, matching `depparse` and the Rust binary:
    # the pack directory is an explicit argument, never a silent Hub lookup.
    if not args.pack:
        print(f"{task} needs --pack <dir>", file=sys.stderr)
        return 1
    try:
        pipe = Pipeline(**{f"{task}_pack": args.pack})
        items = getattr(pipe, task)(_read_text(args.text))
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(_tag_rows(items, task), ensure_ascii=False))
    else:
        for item in items:
            label = item.label if task == "ner" else item.tag
            print(f"{item.text}\t{label}")
    return 0


def _score(args) -> int:
    if not args.pack:
        print("score needs --pack <dir>", file=sys.stderr)
        return 1
    query, passage = args.text
    try:
        score = ModelPack(args.pack).score_pairs(query, passage)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"score": score}))
    else:
        print(f"{score:.6f}")
    return 0


def _hub(args) -> int:
    if args.hub_command == "pull":
        try:
            # Pass the pin through even for a pack: `pull` refuses one there
            # instead of letting it read as a check that never happened.
            print(hub.pull(args.name, sha256=args.sha256, force=args.force))
        except (OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr)
            return 1
    elif args.hub_command == "path":
        try:
            print(hub.path(args.name))
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
    elif args.hub_command == "info":
        try:
            info = hub.info(args.name)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        if info is None:
            print(f"{args.name}\tmissing")
        else:
            marker = "\tpartial" if info.get("partial") else ""
            print(f"{info['name']}\t{info['path']}\t{info['bytes']} bytes{marker}")
    elif args.hub_command == "remove":
        try:
            removed = hub.remove(args.name)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        print("removed" if removed else "not cached")
    elif args.hub_command == "unlock":
        try:
            cleared = hub.unlock(args.name)
        except (OSError, ValueError, RuntimeError) as error:
            print(error, file=sys.stderr)
            return 1
        print("unlocked" if cleared else "no lock")
    elif args.hub_command == "verify":
        try:
            valid = hub.verify(args.name)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        print("verified" if valid else "invalid")
        return 0 if valid else 1
    else:
        for name, model in hub.MODELS.items():
            entry = hub.info(name)
            if entry is None:
                status = "missing"
            elif entry.get("partial"):
                status = "partial"
            elif entry.get("bytes") == model.size:
                # The size is enough to spot a foreign or truncated file, but it
                # never proves the digest, so the word says which check ran.
                status = "cached (unverified)"
            else:
                # The size is enough to call a foreign or truncated file
                # `corrupt`, and it costs one `stat` instead of reading 2.2 GiB.
                # `hub verify` is still the command that checks the digest.
                status = "corrupt"
            print(f"{name}\t{status}\t{model.filename}")
        # Both pack tables, and `cached` rather than `verify`: the Rust binary lists
        # a pack whose three required files exist as `cached` and only calls a
        # half-filled directory `partial`. Walking `PACKS` alone hid the standalone
        # packs, and re-hashing against a manifest reported a usable pack as corrupt.
        for name in list(hub.PACKS) + list(hub.STANDALONE_PACKS):
            entry = hub.info(name)
            if entry is None:
                status = "missing"
            elif entry.get("partial"):
                status = "partial"
            elif hub.cached(name) is not None:
                status = "cached"
            else:
                status = "partial"
            print(f"{name}\t{status}\tpack")
    return 0


def _load_embeddings(name: Optional[str]) -> Embeddings:
    value = name or "rishe-embed-fa-300-v2"
    direct = Path(value)
    if direct.is_file():
        return Embeddings(direct)
    if (
        value.endswith(".vec")
        or value.endswith(".rvec")
        or "/" in value
        or "\\" in value
    ):
        raise FileNotFoundError(f"embedding file not found: {value}")
    cached = hub.cached(value)
    if cached is None:
        raise FileNotFoundError(
            f"{value!r} is not cached; run `rishe hub pull {value}`"
        )
    return Embeddings(cached)


def _maskers(args) -> Optional[List[str]]:
    """The `--maskers` chain the command line asked for, or ``None`` for defaults.

    ``--maskers ""`` and ``--maskers ,`` both flatten to an empty list, which the
    engine reads as "mask nothing"; the caller turns that into a usage error.
    """
    chosen = getattr(args, "maskers", None)
    if chosen is None:
        return None
    return [masker for value in chosen for masker in value.split(",") if masker]


def _embedding(args) -> int:
    try:
        vectors = _load_embeddings(args.model)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    if args.command == "embed":
        try:
            text = _read_text(args.text)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        vector = vectors.sentence_vector(text)
        if args.json:
            print(json.dumps(vector))
        else:
            print(" ".join(f"{value:.6f}" for value in vector))
        return 0

    if args.command == "similar":
        neighbours = vectors.most_similar(args.word, args.top)
        if not neighbours:
            print(f"{args.word!r} is not in the vocabulary", file=sys.stderr)
            return 1
        if args.json:
            rows = [{"word": word, "score": score} for word, score in neighbours]
            print(json.dumps(rows, ensure_ascii=False))
        else:
            for word, score in neighbours:
                print(f"{word}\t{score:.4f}")
        return 0

    score = vectors.similarity(args.first, args.second)
    if score is None:
        print(
            f"out of vocabulary: {args.first!r} or {args.second!r}",
            file=sys.stderr,
        )
        return 1
    if args.json:
        print(json.dumps({"score": score}))
    else:
        print(f"{score:.6f}")
    return 0


def _string_list(value: object, fallback: List[str]) -> List[str]:
    """A request's masker list; a wrong JSON type counts as absent, as with ``text``."""
    if not isinstance(value, list):
        return fallback
    return [item for item in value if isinstance(item, str)]


def _string(value: object, fallback: Optional[str]) -> Optional[str]:
    """A request string field; a wrong JSON type counts as absent."""
    return value if isinstance(value, str) else fallback


def _serve(
    pipe: Pipeline,
    stages: List[str],
    mask_token: Optional[str],
    embeddings: Optional[Embeddings] = None,
) -> int:
    """Answer protocol-1 JSON lines (`docs/serve-schema.md`) until stdin ends."""
    stream = getattr(sys.stdin, "buffer", sys.stdin)

    def emit(payload: dict) -> bool:
        """Write one reply line; False once the reader has closed the pipe."""
        try:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            return True
        except BrokenPipeError:
            return False
        except OSError as error:
            # Windows reports a closed pipe as a plain OS error, not BrokenPipeError.
            if getattr(error, "errno", None) in (32, 22):
                return False
            raise

    # An unbounded `for raw in stream` grows a buffer until it finds a newline,
    # so a client that streams bytes and never sends one grows the process
    # without bound. `readline(limit)` caps the read; a longer line is answered
    # with the error envelope and its remainder discarded, exactly as the Rust
    # server does (see docs/serve-schema.md).
    max_line = _MAX_SERVE_LINE
    while True:
        raw = stream.readline(max_line + 1)
        if not raw:
            break
        terminator = b"\n" if isinstance(raw, bytes) else "\n"
        oversized = len(raw) > max_line and not raw.endswith(terminator)
        if oversized:
            if not emit({"ok": False, "error": "request line is too long"}):
                return _end_serve()
            while True:
                rest = stream.readline(max_line)
                if not rest or rest.endswith(terminator):
                    break
            continue
        if isinstance(raw, bytes):
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                if not emit({"ok": False, "error": "request line is not valid UTF-8"}):
                    return _end_serve()
                continue
        else:
            line = raw.strip()
        if not line:
            continue
        try:
            try:
                request = json.loads(line)
            except ValueError as error:
                raise ValueError(f"invalid JSON: {error}") from error
            if not isinstance(request, dict):
                raise ValueError("request has no command")
            command = request.get("command")
            if not isinstance(command, str):
                raise ValueError("request has no command")
            text = request.get("text")
            if not isinstance(text, str):
                text = ""
            if command == "version":
                result = {"name": "rishe", "protocol": 1, "version": _version()}
            elif command == "normalize":
                result = pipe.normalize(text)
            elif command == "tokenize":
                result = pipe.tokenize(text)
            elif command == "lemmatize":
                result = pipe(text).lemmas
            elif command == "date":
                result = _date_payload(text)
            elif command == "mask":
                result = pipe.mask(
                    text,
                    _string_list(request.get("maskers", request.get("stages")), stages),
                    _string(request.get("mask_token"), mask_token),
                )
            elif command == "depparse":
                result = [
                    {
                        "text": item.text,
                        "head": item.head,
                        "relation": item.relation,
                        "start": item.start,
                        "end": item.end,
                    }
                    for item in pipe.depparse(text)
                ]
            elif command in ("pos", "ner", "ezafe"):
                items = getattr(pipe, command)(text)
                result = _tag_rows(items, command)
            elif command in ("embed", "similar", "similarity"):
                if embeddings is None:
                    raise ValueError("serve has no embedding model; pass --model")
                if command == "embed":
                    result = embeddings.sentence_vector(text)
                elif command == "similar":
                    word = _string(request.get("word"), text)
                    count = request.get("n", 5)
                    if (
                        isinstance(count, bool)
                        or not isinstance(count, int)
                        or not 0 <= count <= 2**64 - 1
                    ):
                        count = 5
                    result = [
                        {"word": candidate, "score": score}
                        for candidate, score in embeddings.most_similar(word, count)
                    ]
                else:
                    first = request.get("a")
                    if not isinstance(first, str):
                        first = text
                    second = request.get("b")
                    if not isinstance(second, str):
                        raise ValueError("similarity needs `a` and `b`")
                    score = embeddings.similarity(first, second)
                    if score is None:
                        raise ValueError(
                            f"out of vocabulary: {first!r} or {second!r}"
                        )
                    result = {"score": score}
            else:
                raise ValueError(f"unknown command: {command}")
            response = {"ok": True, "result": result}
        except Exception as error:  # keep the server alive on bad requests
            response = {"ok": False, "error": str(error)}
        if not emit(response):
            return _end_serve()
    return 0


def _end_serve() -> int:
    """Exit quietly once the reader closed stdout.

    The output pipe is gone, so dropping the buffered writer would raise on
    interpreter shutdown; hand it to /dev/null first.
    """
    _discard_stdout()
    return 0


def _discard_stdout() -> None:
    """Point stdout at /dev/null so interpreter shutdown cannot fail on a dead pipe."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError):
        pass


def _read_text(source: Optional[Union[str, List[str]]]) -> str:
    """Text from the positional words, joined like the Rust binary does, or stdin.

    Only *no* words (or the single word ``-``) means stdin. An explicit empty
    string is an empty document: it used to read stdin, so
    ``rishe normalize ""`` blocked on a pipe the Rust binary ignores.
    """
    if source is None:
        parts: List[str] = []
    elif isinstance(source, list):
        parts = source
    else:
        parts = [source]
    if not parts or parts == ["-"]:
        # Strip the newline the shell adds, not the document's own leading space.
        return sys.stdin.read().rstrip("\r\n")
    return " ".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
