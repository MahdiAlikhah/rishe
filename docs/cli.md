# Command line

The `rishe` command ships with the Python package (`pip install rishe`) and as a
Rust binary (`cargo install rishe`). Both accept text as an argument or read it
from stdin when the argument is omitted. The Hub and JSON-lines server commands
are available in both binaries; `rishe convert`, which rewrites embedding files,
ships with the Rust binary.

```bash
rishe normalize "مي كنم"                 # می‌کنم
rishe tokenize "سلام دنیا"               # سلام دنیا
rishe tokenize "سلام دنیا" --json        # ["سلام", "دنیا"]
rishe lemmatize "می‌روم" --json           # ["رفت"]
rishe mask --maskers url "به https://a.b برو"
# به <URL> برو
```

`mask` applies `DEFAULT_MASKERS`, which is every masker except `stopwords` and
`offensive` (they delete words, so they stay opt-in). Pass `--maskers` to choose,
and `--mask-token` to override the per-masker default. Both binaries accept
comma-separated names and repeated flags (`--maskers url,email`); the `<URL>` and
`<EMAIL>` placeholders survive the later maskers.

`rishe tokenize` prints surface tokens and does not normalize; compose the
commands for the normalizing path:

```bash
rishe normalize "مي كنم" | rishe tokenize    # می‌کنم  (one token)
```

## Exit codes

Both the console script and the Rust binary return the same statuses; the full
contract, including error-message rules, lives in [errors.md](errors.md).

| status | meaning |
| --- | --- |
| `0` | success, including `--help` and `--version` |
| `2` | usage error: unknown command, unknown or missing option value, wrong argument count |
| `1` | any failure after a valid command line |

A valid command line that cannot do its work exits `1`: a missing or unreadable
file, a corrupt embedding, an unparseable date, an out-of-vocabulary word, a
pack or model that fails to load, a network or cache error, or a `serve` startup
failure. Errors go to stderr and stdout carries only results. `serve` reports a
bad request line in the response object (`{"ok": false, ...}`) and keeps
running, so it exits `0` unless it fails to start.

## Date parsing

`rishe date` accepts `۱۴۰۲/۰۵/۱۲`, `1402-5-12`, `12.5.1402` and
`۱۲ مرداد ۱۴۰۲`, and prints the Gregorian ISO date. A numeric year of `1700` or
more is rejected rather than read as a Jalali year, so a Gregorian ISO date is a
clean error instead of a date 621 years off; write a far year with a month name.

```bash
rishe date "۱۲ مرداد ۱۴۰۲"                # 2023-08-03
rishe date "1402/05/12" --json            # jalali + gregorian + ISO
```

```python
from rishe import parse_date

date = parse_date("۱۲ مرداد ۱۴۰۲")
date.iso                # '2023-08-03'
date.format_persian()   # '۱۲ مرداد ۱۴۰۲'
```

In Rust the same logic is available as `rishe::dates`:

```rust
let date = rishe::dates::parse("۱۲ مرداد ۱۴۰۲").expect("date");
assert_eq!(date.to_iso().as_deref(), Some("2023-08-03"));
assert_eq!(date.format_persian(), "۱۲ مرداد ۱۴۰۲");
```

## Dependency parsing

`rishe depparse` loads a depparse pack and prints one word, head index and
relation per line. `head` is zero-based; `-` marks the root.

```bash
rishe hub pull depparse-compact
rishe depparse --pack "$(rishe hub info depparse-compact | cut -f2)" \
  "کتاب‌های خوب را به دوستانم می‌دهم."
# کتاب‌های	5	obj
# خوب	0	amod
# را	0	case
# به	4	case
# دوستانم	5	obl:arg
# می‌دهم	-	root
# .	5	punct
```

The Python API returns `Dependency` objects with `text`, `head`, `relation`,
`start` and `end`:

```python
from rishe import Pipeline

pipe = Pipeline(depparse_pack="path/to/depparse")
for item in pipe.depparse("کتاب‌های خوب را به دوستانم می‌دهم."):
    print(item.text, item.head, item.relation)
```

## Embeddings

`rishe embed`, `rishe similar` and `rishe similarity` use a static word-vector
model. `--model` accepts a file path (`.vec` or `.rvec`) or a hub model name; it
defaults to `rishe-embed-fa-300-v2`, so pull that once.

```bash
rishe hub pull rishe-embed-fa-300-v2
rishe similar کتاب --top 5
rishe similarity کتاب خوب
rishe embed "این کتاب خوب است" --json
```

`similar` prints `word<TAB>score`, `similarity` prints one score, and `embed`
prints the mean sentence vector (space-separated floats, or a JSON array with
`--json`). Out-of-vocabulary words exit with status 1; see
[Exit codes](#exit-codes).

`rishe convert` rewrites a word2vec text file in Rishe's compact binary format.
The format is auto-detected on load, so both files behave identically. `f16`
stores each value in two bytes instead of four and changes a stored value by less
than 0.1% relative; together with dropping the decimal text it took the published
300-dimensional pack from 236 MB to 42 MB, about a sixth of the size.

```bash
rishe convert model.vec model.rvec            # f16 by default
rishe convert model.vec model.f32.rvec --dtype f32
```

The JSON-lines server accepts the same three commands when started with
`--model`: `{"command":"similar","word":"کتاب","n":5}`,
`{"command":"similarity","a":"کتاب","b":"خوب"}` and
`{"command":"embed","text":"این کتاب خوب است"}`.

## Models

Downloads are explicit; the base install never touches the network.

```bash
rishe hub list                             # registered models and cache status
rishe hub pull rishe-embed-fa-300-v2       # 42 MB, checksum-verified
rishe hub path rishe-embed-fa-300-v2       # local cache path
rishe hub pull rishe-embed-fa-300          # 135 MB, the 0.9.x pack
rishe hub pull hazm-fasttext-300           # 2.3 GB external comparison model
rishe hub pull https://example.com/fa.vec --sha256 <64-hex-digest>
```

```bash
rishe hub list
rishe hub pull depparse-compact
rishe hub info depparse-compact
rishe hub verify depparse-compact
rishe hub remove depparse-compact    # delete it, including a partial pull
rishe hub unlock depparse-compact    # clear a lock left by a killed pull
```

Models land in `$RISHE_HOME/models` or `~/.cache/rishe/models`, and
`rishe.hub.path(name)` returns the local path for
`rishe.Embeddings(...)`.

`hub list` reads one `stat` per model, so a file of the published length that is not
that model shows as `cached (unverified)`; only `hub verify` hashes the file.

An interrupted pull leaves a `<file>.part` next to the cache file, or a
half-filled pack directory. The next `hub pull` resumes from it — and starts over
from zero if that prefix turns out not to belong to the remote object — `hub list`
and `hub info` report it as `partial` with the bytes already on disk, and
`hub remove` deletes it, including a `rishe-models-manifest.json.part` left by an
interrupted manifest download. A killed pull also leaves a `.lock` that refuses a
retry for an hour; `hub unlock <name>` clears it without deleting the cached
files (`--force` re-downloads but does not bypass the lock). A lock that a
running download is still refreshing is refused: deleting it would let a second
process append to the same `.part`. A download refreshes its lock on every chunk
and a single read times out after two minutes, so a lock quiet for three minutes is
the one `unlock` will clear: the extra minute is the margin that keeps a live pull
from being cut off exactly at the read timeout.

`hub pull <url>` needs a URL that ends in a plain file name, and the file lands in
the cache directory. A URL whose last segment is empty, `.`/`..`, or that contains
a path separator or a drive prefix is refused rather than written outside the
cache. A query string or fragment is dropped: `…/fa.vec?download=true` is cached as
`fa.vec`. A task pack is verified against the registry manifest's own digests, so
`--sha256` is refused for a pack name instead of being ignored.

### Reranking

`rishe score` returns one cross-encoder relevance logit for a query/passage pair.
Higher is more relevant; the value is only comparable within one pack, so use it
to order candidates rather than to judge a passage on its own.

```bash
rishe hub pull rishe-rerank-mmarco-minilmv2    # 130 MB, Apache 2.0
rishe score --pack "$(rishe hub path rishe-rerank-mmarco-minilmv2)" \
  "پایتخت ایران کجاست" "تهران پایتخت ایران است"
# 6.966631
```

Both texts are required: a wrong count is a usage error (exit 2) on every build,
including one compiled without the `models` feature. `--json` emits
`{"score": ...}`.

## JSON-lines server

`rishe serve` reads one JSON object per line from stdin and writes one JSON
response per line. It is dependency-free and keeps one `Pipeline` alive across
requests.

Pass `--model` (and/or `--pos-pack`, `--depparse-pack`, ...) to load optional
models once for the whole session. The embedding commands are only available
when `--model` is set.

```bash
printf '%s\n' \
  '{"command":"normalize","text":"مي كنم"}' \
  '{"command":"tokenize","text":"سلام دنیا"}' \
  '{"command":"mask","text":"info@a.co","stages":["email"]}' \
  | rishe serve
```

```json
{"ok": true, "result": "می‌کنم"}
{"ok": true, "result": ["سلام", "دنیا"]}
{"ok": true, "result": "<EMAIL>"}
```
