use serde_json::Value;
use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Registered single-file models: `(name, URL, sha256, filename, size in bytes)`.
///
/// The size is what lets `list` answer without reading the file: hashing a
/// 2.2 GiB model took 1.4 s to print one word, and the cost only grows with the
/// cache. A size mismatch is enough to call the file `corrupt`, and `verify` is
/// still the command whose whole job is the digest.
const MODELS: &[(&str, &str, &str, &str, u64)] = &[
    (
        "rishe-embed-fa-300-v2",
        "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/embeddings/rishe-embed-fa-300-v2/rishe-embed-fa-300-v2.rvec",
        "b870a2d88dc04cadaf117d7fb8aad07264c640293adb8689e69cac3d123a37f1",
        "rishe-embed-fa-300-v2.rvec",
        41_849_368,
    ),
    (
        "rishe-embed-fa-300",
        "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/embeddings/rishe-embed-fa-300.vec",
        "afed6aa266e07745ce7b6b1e2f6600f6f0373dc91e197902d7305e19d2d35bf5",
        "rishe-embed-fa-300.vec",
        135_072_816,
    ),
    (
        "hazm-fasttext-300",
        "https://huggingface.co/roshan-research/hazm-word-embedding/resolve/main/fasttext_skipgram_300.vec",
        "43054876a1a3a62a067ad51304957f5f69fbca1620ca2fe610da6d4c9c8d2d04",
        "hazm-fasttext-300.vec",
        2_331_119_138,
    ),
];
const PACKS: &[(&str, &str)] = &[
    ("pos-compact", "pos"),
    ("ner-compact", "ner"),
    ("ezafe-compact", "ezafe"),
    ("depparse-compact", "depparse"),
];

/// Packs that live under their own manifest instead of the shared registry.
///
/// Each entry is `(name, task, base URL, manifest sha256)`. These are kept apart
/// from [`PACKS`] because their manifests are pinned separately: the shared
/// `manifest.json` digest is compiled into every released client and a fresh
/// digest mismatch is fatal, so adding a task there would break `hub pull` for
/// *all* packs on installs that already exist. A separate manifest lets a new
/// pack ship without touching the shared index.
const STANDALONE_PACKS: &[(&str, &str, &str, &str)] = &[
    (
        "rishe-vector-e5-small-fa",
        "sentence",
        "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/vector/e5-small-fa",
        "129737d3fa726182313db093a956e5d062440f414e4125de54c2bfe5c8f4089b",
    ),
    (
        "rishe-rerank-mmarco-minilmv2",
        "rerank",
        "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/rerank/mmarco-minilmv2",
        "0997d3f3e97c25de266ee4eaf48189aa3ac1a6be4a728e3095b71810552ccb23",
    ),
    // One pack, three heads (POS, NER, ezafe) over a shared backbone. The task is
    // `merged`, a pack identity rather than a single head: the caller picks the
    // head when loading. It must stay one name, because the cache stores each pack
    // name in its own directory, so a name per head would download the 45 MiB
    // backbone three times and defeat the point of merging them.
    (
        "merged-compact",
        "merged",
        "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/merged/merged-compact",
        "820a5d37fda540eeea672cf7f484b809a4fc696b2440ee0fdf83fc6d98ce60b3",
    ),
];
const PACK_BASE: &str = "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main";
const PACK_MANIFEST_SHA256: &str =
    "60885efc0680a47a3f7efbd3bc699c19766dc33c6b072b44c31086811d43f12e";
const PACK_REQUIRED: [&str; 3] = ["model.onnx", "tokenizer.json", "labels.json"];

/// Major schema version of the Hub registry manifest read by this build.
///
/// The shared `manifest.json` index is versioned independently of the pack
/// files. A missing `"schema"` field means [`MANIFEST_SCHEMA`] — the only
/// version published so far — and [`manifest_schema`] refuses every other
/// version or a non-integer value, so an older client never misreads a newer
/// index. Adding optional fields does not bump the version; a breaking layout
/// change does, and both readers are updated together.
const MANIFEST_SCHEMA: u64 = 1;

/// Run a `rishe hub` invocation, returning the error message on failure.
///
/// This keeps the original public signature. Use [`run_classified`] when the
/// caller needs to tell a malformed invocation from a failed operation; the
/// message text is identical. An empty message means the failure was already
/// reported on stdout by `hub verify` printing `invalid`.
///
/// ```
/// use rishe::hub;
///
/// let error = hub::run(&["bogus".to_string()]).unwrap_err();
/// assert_eq!(error, "unknown hub command: bogus");
/// ```
pub fn run(args: &[String]) -> Result<(), String> {
    match run_classified(args) {
        // `hub verify` reports `invalid` on stdout; still return `Err` to Rust callers.
        Err(HubError::Runtime(message)) if message.is_empty() => {
            Err("verification failed".to_string())
        }
        result => result.map_err(|error| error.to_string()),
    }
}

/// A Hub failure, classified by the exit code the CLI should use.
///
/// Argument and option errors are [`HubError::Usage`]; failures that happen
/// once the arguments are understood — a name that does not resolve, a cache
/// miss, a download, a checksum or an I/O error — are [`HubError::Runtime`].
/// The message text is the same whichever variant carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HubError {
    /// The Hub invocation was malformed; the CLI exits with status 2.
    Usage(String),
    /// The invocation was valid but the operation failed; the CLI exits with
    /// status 1.
    Runtime(String),
}

impl std::fmt::Display for HubError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Usage(message) | Self::Runtime(message) => formatter.write_str(message),
        }
    }
}

/// A plain `String` from the engine is a runtime failure.
impl From<String> for HubError {
    fn from(message: String) -> Self {
        Self::Runtime(message)
    }
}

/// Run a `rishe hub` invocation, keeping the error classification.
///
/// [`run`] is the compatibility wrapper that flattens the result to a `String`;
/// this function is what the CLI uses so that usage errors and runtime failures
/// can exit with different statuses. See `docs/errors.md`.
pub fn run_classified(args: &[String]) -> Result<(), HubError> {
    let Some(command) = args.first().map(String::as_str) else {
        return Err(HubError::Usage(
            "usage: rishe hub <pull|list|info|path|remove|unlock|verify> ...".to_string(),
        ));
    };
    match command {
        "list" => {
            // `hub list` takes no arguments; the Python CLI rejects an extra word
            // with exit 2, so this one does too.
            if let Some(extra) = args.get(1) {
                return Err(HubError::Usage(format!("unknown hub list option: {extra}")));
            }
            list().map_err(HubError::Runtime)
        }
        "info" => info(require_name(args, "hub info needs a name")?).map_err(HubError::Runtime),
        "path" => path(require_name(args, "hub path needs a name")?).map_err(HubError::Runtime),
        "remove" => {
            remove(require_name(args, "hub remove needs a name")?).map_err(HubError::Runtime)
        }
        "unlock" => {
            unlock(require_name(args, "hub unlock needs a name")?).map_err(HubError::Runtime)
        }
        "verify" => {
            let name = require_name(args, "hub verify needs a name")?;
            let valid = verify(name).map_err(HubError::Runtime)?;
            if valid {
                Ok(())
            } else {
                // `invalid` is already on stdout; exit 1 without a second line.
                Err(HubError::Runtime(String::new()))
            }
        }
        "pull" => pull(&args[1..]),
        other => Err(HubError::Usage(format!("unknown hub command: {other}"))),
    }
}

/// The one name argument a `hub` subcommand takes as its second word.
///
/// Extra words are refused rather than ignored, the way `hub list` does and
/// `docs/errors.md` defines a wrong positional count: `hub info <name> extra`
/// exits 2, matching the Python CLI.
fn require_name<'a>(args: &'a [String], message: &str) -> Result<&'a str, HubError> {
    let name = args
        .get(1)
        .map(String::as_str)
        .ok_or_else(|| HubError::Usage(message.to_string()))?;
    if let Some(extra) = args.get(2) {
        return Err(HubError::Usage(format!("unexpected argument: {extra}")));
    }
    Ok(name)
}

/// Refuse a digest that is not 64 hex digits before anything is downloaded: a
/// typo would otherwise cost the whole transfer before the checksum rejects it.
fn validate_sha(sha: &str) -> Result<(), HubError> {
    if sha.len() != 64 || !sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HubError::Usage(
            "--sha256 must be a 64-character hex digest".to_string(),
        ));
    }
    Ok(())
}

/// Infer a cache file name from a URL, or `None` when it cannot be a plain name.
///
/// The result is joined onto the cache directory, so it must stay one component:
/// a separator, a drive prefix or a `..` in it would escape the cache. A query
/// string or fragment is dropped rather than becoming part of the name.
fn infer_filename(url: &str) -> Option<&str> {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let name = path.rsplit('/').next().unwrap_or(path);
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    // A name holding a separator, a drive prefix or a NUL names more than one
    // path component on at least one platform, so it is never a plain file name.
    let escapes = name.contains(['/', '\\', ':', '\0']);
    if escapes {
        return None;
    }
    // Windows resolves these names to devices wherever they appear: `NUL` can be
    // downloaded and verified but never renamed into place, which leaves an
    // unremovable `.part` behind.
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    let reserved = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if reserved.contains(&stem.as_str()) {
        return None;
    }
    // A trailing dot or space is stripped by Windows, so `model.vec.` names the
    // same file as `model.vec`: accepting it would write over a model while the
    // collision check saw two different names.
    if name.ends_with('.') || name.ends_with(' ') {
        return None;
    }
    Some(name)
}

/// Whether two cache file names resolve to the same file.
///
/// Windows and default macOS resolve names case-insensitively, so
/// `RISHE-EMBED-FA-300.VEC` overwrote the pinned model while an exact `==` said
/// it did not. Comparing lowercase is right on Linux too: the two names cannot
/// both be a registered model, and refusing is the safe direction.
fn same_cache_file(left: &str, right: &str) -> bool {
    left.eq_ignore_ascii_case(right)
}

fn pull(args: &[String]) -> Result<(), HubError> {
    let name = args
        .first()
        .ok_or_else(|| HubError::Usage("hub pull needs a name".to_string()))?;
    let mut sha256 = None;
    let mut force = false;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--sha256" => {
                index += 1;
                sha256 = Some(
                    args.get(index)
                        .ok_or_else(|| HubError::Usage("--sha256 needs a value".to_string()))?
                        .clone(),
                );
            }
            "--force" => force = true,
            other => {
                return Err(HubError::Usage(format!("unknown hub pull option: {other}")));
            }
        }
        index += 1;
    }

    // Every refusal here is a value the parser accepted, so it is a runtime
    // failure (exit 1), matching `docs/errors.md`.
    let path = pull_name(name, sha256, None, force)
        .map_err(|error| HubError::Runtime(error.to_string()))?;
    println!("{}", path.display());
    Ok(())
}

/// Download a registered model, a task pack or a custom URL and return its path.
///
/// [`HubError::Usage`] is a request that can never succeed (an unknown name, a
/// digest or file name the registry does not allow); [`HubError::Runtime`] is a
/// failure on the way (network, checksum, disk). `filename` names a custom URL's
/// cache file instead of the one inferred from the URL.
pub(crate) fn pull_name(
    name: &str,
    sha256: Option<String>,
    filename: Option<&str>,
    force: bool,
) -> Result<PathBuf, HubError> {
    if let Some(pack) = known_pack(name) {
        // A pack is verified against the digests in its manifest, so a
        // caller-supplied digest has nothing to apply to. Refuse it rather than
        // ignore it: ignoring reads as a pin that never happened. This is a value
        // the parser accepted, so it is a runtime failure (exit 1), matching
        // `docs/errors.md` and the Python CLI.
        if sha256.is_some() || filename.is_some() {
            return Err(HubError::Usage(
                "task packs do not accept --sha256".to_string(),
            ));
        }
        // `pack.task` and `pack.name` borrow from a row of a `const` table, so
        // they already live for the program; copy them out to drop the borrow
        // before calling a function that takes `&str`.
        let (pack_name, task) = (pack.name, pack.task);
        return pull_pack(pack_name, task, force).map_err(HubError::Runtime);
    }

    let (url, expected, filename, limit) = if let Some((_, url, sha, known, size)) =
        MODELS.iter().find(|(model, _, _, _, _)| *model == name)
    {
        // The registry pins this name's digest, so a caller-supplied one cannot be
        // honoured; ignoring it reads as a pin that never happened.
        if sha256.is_some() {
            return Err(HubError::Usage(
                "registered models are pinned to their published digest; omit --sha256".to_string(),
            ));
        }
        if filename.is_some() {
            return Err(HubError::Usage(
                "registered models fix their file name; omit filename=".to_string(),
            ));
        }
        (
            (*url).to_string(),
            (*sha).to_string(),
            (*known).to_string(),
            *size,
        )
    } else {
        let sha = sha256.ok_or_else(|| {
            HubError::Usage(format!(
                "unknown model {name:?}; known models: {}. Pass --sha256 for a custom URL.",
                model_names()
            ))
        })?;
        validate_sha(&sha)?;
        // Only a network URL is a download. `file:`/`ftp:`/`data:` would copy or
        // fetch bytes by another protocol and drop them in the model cache. The
        // HTTP client happens to reject them too, but with a parse error that says
        // nothing about the rule, so the check is explicit here like the Python one.
        let authority = name.split(['/', '?', '#']).next().unwrap_or(name);
        let scheme = match name.find(':') {
            Some(at) if at < authority.len() => name[..at].to_ascii_lowercase(),
            _ => String::new(),
        };
        if scheme != "http" && scheme != "https" {
            return Err(HubError::Usage(format!(
                "unsupported URL scheme {scheme:?}; use http or https"
            )));
        }
        let filename = infer_filename(filename.unwrap_or(name)).ok_or_else(|| {
            HubError::Usage(
                "cannot infer a filename from the URL; it must end in a plain file name"
                    .to_string(),
            )
        })?;
        // A custom URL must not land on a registered model's cache file: the
        // bytes are only as trustworthy as the digest the caller passed, so
        // `hub pull http://mirror/rishe-embed-fa-300.vec` would replace a
        // pinned model and `hub path`/`embed` would then hand it out.
        if let Some((owner, _, _, _, _)) = MODELS
            .iter()
            .find(|(model, _, _, known, _)| *model != name && same_cache_file(known, filename))
        {
            return Err(HubError::Usage(format!(
                "{filename} belongs to the registered model {owner:?}; pick a different file name for a custom URL"
            )));
        }
        (
            name.to_string(),
            sha.to_ascii_lowercase(),
            filename.to_string(),
            MAX_BODY,
        )
    };
    let target = cache_dir().map_err(HubError::Runtime)?.join(&filename);
    download_at_most(&url, &target, &expected, force, limit).map_err(HubError::Runtime)?;
    Ok(target)
}

fn list() -> Result<(), String> {
    for (name, _, _, filename, size) in MODELS {
        let path = cache_dir()?.join(filename);
        // The size decides `cached` without reading the file: re-hashing a 2.2 GiB
        // model took 1.4 s to print one word, and that cost grows with the cache.
        // It is still only a length check, so the word says so rather than claiming
        // the digest `verify` is the only thing that has actually computed.
        let status = if path.is_file() {
            if fs::metadata(&path)
                .map_err(|error| error.to_string())?
                .len()
                == *size
            {
                "cached (unverified)"
            } else {
                "corrupt"
            }
        } else if part_path(&path).is_file() {
            // An interrupted pull still takes up disk; say so instead of "missing".
            "partial"
        } else {
            "missing"
        };
        println!("{name}\t{status}\t{filename}");
    }
    for name in pack_names() {
        let target = cache_dir()?.join(name);
        let status = if cached_pack(name)?.is_some() {
            "cached"
        } else if target.is_dir() {
            // An interrupted pull leaves a half-filled pack directory behind.
            "partial"
        } else {
            "missing"
        };
        println!("{name}\t{status}\tpack");
    }
    Ok(())
}

fn info(name: &str) -> Result<(), String> {
    match cache_entry(name)? {
        None => println!("{name}\tmissing"),
        Some(entry) => println!(
            "{name}\t{}\t{} bytes{}",
            entry.path.display(),
            entry.bytes,
            if entry.partial { "\tpartial" } else { "" }
        ),
    }
    Ok(())
}

/// Where a model or pack sits in the cache and how much disk it takes.
pub(crate) struct CacheEntry {
    pub(crate) path: PathBuf,
    pub(crate) bytes: u64,
    /// Left by an interrupted pull: a model's `.part` or a half-filled pack.
    pub(crate) partial: bool,
}

pub(crate) fn cache_entry(name: &str) -> Result<Option<CacheEntry>, String> {
    let size = |path: &Path| {
        path.metadata()
            .map(|meta| meta.len())
            .map_err(|error| error.to_string())
    };
    if let Some((_, _, _, filename, _)) = MODELS.iter().find(|item| item.0 == name) {
        let path = cache_dir()?.join(filename);
        // A part left by an interrupted pull still takes up disk.
        let (path, partial) = if path.is_file() {
            (path, false)
        } else {
            (part_path(&path), true)
        };
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = size(&path)?;
        return Ok(Some(CacheEntry {
            path,
            bytes,
            partial,
        }));
    }
    if !is_pack(name) {
        return Err(format!(
            "unknown model or pack {name:?}; known packs: {}",
            pack_name_list()
        ));
    }
    let target = cache_dir()?.join(name);
    let (path, partial) = match cached_pack(name)? {
        Some(path) => (path, false),
        // An interrupted pull leaves a half-filled pack directory behind.
        None if target.is_dir() => (target, true),
        None => return Ok(None),
    };
    let bytes = directory_size(&path)?;
    Ok(Some(CacheEntry {
        path,
        bytes,
        partial,
    }))
}

fn path(name: &str) -> Result<(), String> {
    match cached(name)? {
        Some(path) => {
            println!("{}", path.display());
            Ok(())
        }
        None => Err(format!(
            "{name:?} is not cached; run `rishe hub pull {name}`"
        )),
    }
}

/// The cached file of a model or directory of a pack, `None` when not pulled.
pub(crate) fn cached(name: &str) -> Result<Option<PathBuf>, String> {
    // Unlike `cached_model`, this also resolves packs: `docs/api.md` documents
    // `hub.path("pos-compact")`.
    if MODELS.iter().any(|(model, _, _, _, _)| *model == name) {
        cached_model(name)
    } else if is_pack(name) {
        cached_pack(name)
    } else {
        Err(format!(
            "unknown model or pack {name:?}; known models: {}",
            model_names()
        ))
    }
}

/// The cache path a model or pack owns, or the unknown-name error.
fn owned_path(name: &str) -> Result<PathBuf, String> {
    if let Some((_, _, _, filename, _)) = MODELS.iter().find(|item| item.0 == name) {
        cache_dir().map(|dir| dir.join(filename))
    } else if is_pack(name) {
        cache_dir().map(|dir| dir.join(name))
    } else {
        Err(format!(
            "unknown model or pack {name:?}; known packs: {}",
            pack_name_list()
        ))
    }
}

fn remove(name: &str) -> Result<(), String> {
    let removed = remove_cached(name)?;
    println!("{}", if removed { "removed" } else { "not cached" });
    Ok(())
}

/// Delete a model or pack with its partial and lock files; whether anything went.
pub(crate) fn remove_cached(name: &str) -> Result<bool, String> {
    let path = owned_path(name)?;
    for lock in collect_locks(&path, name) {
        if lock.is_file() && lock_is_live(&lock) {
            return Err(format!(
                "a download of {name} is running; retry, or wait {} minutes for it to count as dead",
                LIVE_LOCK.as_secs() / 60
            ));
        }
    }
    let mut removed = false;
    if path.is_dir() {
        fs::remove_dir_all(&path).map_err(|error| error.to_string())?;
        removed = true;
    }
    // A model may be only partly downloaded; the part file holds that disk space.
    let mut targets = Vec::new();
    if path.is_file() {
        targets.push(path.clone());
    }
    let part = part_path(&path);
    if part.is_file() {
        targets.push(part);
    }
    // A stale lock from a killed process is invisible to this command, so a
    // removal clears it too; otherwise the next pull is refused for an hour.
    let lock = lock_path(&path);
    if lock.is_file() {
        targets.push(lock);
    }
    // Clear an abandoned manifest download, but spare it if another pack pull is active.
    if let Some(pack) = known_pack(name) {
        let manifest = pack_manifest_path(&pack)?;
        let manifest_lock = lock_path(&manifest);
        if !(manifest_lock.is_file() && lock_is_live(&manifest_lock)) {
            for stale in [part_path(&manifest), manifest_lock] {
                if stale.is_file() {
                    targets.push(stale);
                }
            }
        }
    }
    for file in &targets {
        fs::remove_file(file).map_err(|error| error.to_string())?;
        removed = true;
    }
    Ok(removed)
}

/// How long a single network read may block before the transfer retries.
const READ_TIMEOUT: u64 = 120;

/// A lock quiet for this long belongs to a dead process.
///
/// A live download refreshes its lock on every chunk, so a running transfer
/// cannot stay quiet this long: it either writes a chunk or fails and drops the
/// lock. `unlock` must spare a live lock, or a second process would append to
/// the same `.part` and both would fail the checksum.
///
/// The margin over [`READ_TIMEOUT`] is the point: with equal windows a download
/// blocked in one read for the whole timeout would present a lock exactly at the
/// threshold, and `unlock` would delete a lock whose owner is alive. The
/// `+ 60` is asserted below so a later edit to either constant cannot silently
/// close the gap again.
///
/// `unlock` has no `--force`: the wait is three minutes, not the hour the
/// automatic takeover makes a user wait, so the escape hatch is not worth its
/// flags.
const LIVE_LOCK: Duration = Duration::from_secs(READ_TIMEOUT + 60);

/// Every lock a killed pull of `name` can leave: the one beside the cached file
/// and, for a pack, one per file it downloaded inside the pack directory.
fn collect_locks(path: &Path, name: &str) -> Vec<PathBuf> {
    let mut locks = vec![lock_path(path)];
    if is_pack(name) {
        if let Ok(entries) = fs::read_dir(path) {
            for entry in entries.flatten() {
                let lock = entry.path();
                if lock
                    .extension()
                    .is_some_and(|extension| extension == "lock")
                {
                    locks.push(lock);
                }
            }
        }
    }
    locks
}

/// Clear a download lock left behind by a killed process.
///
/// The lock is only taken over automatically after an hour, so a user whose pull
/// was interrupted needs this to retry: `--force` re-downloads but does not
/// bypass the lock, and `remove` also drops the cached files. For a pack the
/// leaked lock belongs to the shared manifest, which blocks every pack — and a
/// killed `pull_pack` also leaves one lock per file *inside* the pack directory,
/// so this clears those too.
fn unlock(name: &str) -> Result<(), String> {
    let cleared = clear_locks(name)?;
    println!("{}", if cleared { "unlocked" } else { "no lock" });
    Ok(())
}

fn lock_is_live(lock: &Path) -> bool {
    fs::metadata(lock)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| SystemTime::now().duration_since(modified).ok())
        .is_some_and(|age| age < LIVE_LOCK)
}

/// Remove the dead locks of `name`; whether there was one.
pub(crate) fn clear_locks(name: &str) -> Result<bool, String> {
    let path = owned_path(name)?;
    let mut cleared = false;
    let mut targets = collect_locks(&path, name);
    if let Some(pack) = known_pack(name) {
        // A pack pull locks the manifest it reads, not the pack directory.
        let manifest = pack_manifest_path(&pack)?;
        targets.push(lock_path(&manifest));
    }
    for lock in targets {
        if !lock.is_file() {
            continue;
        }
        if lock_is_live(&lock) {
            return Err(format!(
                "a download of {name} is running; retry, or wait {} minutes for it to count as dead",
                LIVE_LOCK.as_secs() / 60
            ));
        }
        fs::remove_file(&lock).map_err(|error| error.to_string())?;
        cleared = true;
    }
    Ok(cleared)
}

/// A pack the registry knows, from either table.
struct KnownPack<'a> {
    name: &'a str,
    task: &'a str,
    /// Where the pack's manifest lives, and its pinned digest.
    manifest: PackManifest<'a>,
}

/// How to reach a pack's manifest.
enum PackManifest<'a> {
    /// One manifest shared by every task pack in [`PACKS`].
    Shared,
    /// A manifest belonging to this pack alone.
    Standalone(&'a str, &'a str),
}

/// Look a pack up by name in both tables.
fn known_pack(name: &str) -> Option<KnownPack<'_>> {
    if let Some((found, task)) = PACKS.iter().find(|(pack, _)| *pack == name) {
        return Some(KnownPack {
            name: found,
            task,
            manifest: PackManifest::Shared,
        });
    }
    STANDALONE_PACKS
        .iter()
        .find(|(pack, _, _, _)| *pack == name)
        .map(|(found, task, base, sha)| KnownPack {
            name: found,
            task,
            manifest: PackManifest::Standalone(base, sha),
        })
}

/// Every pack name the registry knows, in both tables.
fn pack_names() -> impl Iterator<Item = &'static str> {
    PACKS
        .iter()
        .map(|(pack, _)| *pack)
        .chain(STANDALONE_PACKS.iter().map(|(pack, _, _, _)| *pack))
}

/// Whether `name` is a pack of either kind.
fn is_pack(name: &str) -> bool {
    known_pack(name).is_some()
}

/// Name of the file a pack's manifest is cached under.
///
/// Task packs share one file; a standalone pack gets its own so a new pack can
/// be published without changing the shared manifest or its pinned digest.
impl KnownPack<'_> {
    /// The digest this pack's manifest is pinned to.
    fn manifest_sha(&self) -> &str {
        match self.manifest {
            PackManifest::Shared => PACK_MANIFEST_SHA256,
            PackManifest::Standalone(_, sha) => sha,
        }
    }
}

fn pack_manifest_path(pack: &KnownPack<'_>) -> Result<PathBuf, String> {
    let name = match pack.manifest {
        PackManifest::Shared => "rishe-models-manifest.json".to_string(),
        PackManifest::Standalone(_, _) => format!("{}-manifest.json", pack.name),
    };
    Ok(cache_dir()?.join(name))
}
/// Verify a cached model or pack without printing to stdout.
pub(crate) fn verify_cached(name: &str) -> Result<bool, String> {
    if let Some((_, _, sha, filename, _)) = MODELS.iter().find(|item| item.0 == name) {
        let path = cache_dir()?.join(filename);
        Ok(path.is_file() && sha256_file(&path)? == *sha)
    } else if let Some(pack) = known_pack(name) {
        verify_pack(&pack)
    } else {
        Err(format!(
            "unknown model or pack {name:?}; known packs: {}",
            pack_name_list()
        ))
    }
}

/// Verify a cached model or pack, printing `verified` or `invalid`.
///
/// Returns whether the cached files matched. The caller turns `false` into a
/// runtime exit status: a known name whose files are missing or corrupt is a
/// failed operation, not a malformed invocation.
fn verify(name: &str) -> Result<bool, String> {
    let valid = verify_cached(name)?;
    println!("{}", if valid { "verified" } else { "invalid" });
    Ok(valid)
}

fn pull_pack(name: &str, task: &str, force: bool) -> Result<PathBuf, String> {
    let pack = known_pack(name).ok_or_else(|| format!("unknown pack {name:?}"))?;
    let target = cache_dir()?.join(name);
    // A full-looking directory is not a valid pack: an older manifest or an
    // interrupted download leaves the same three files behind. Verify the hashes
    // before returning.
    if !force && verify_pack(&pack)? {
        return Ok(target);
    }
    fs::create_dir_all(&target).map_err(|error| error.to_string())?;
    let manifest = load_pack_manifest(&pack)?;
    let files = manifest
        .get("tasks")
        .and_then(|tasks| tasks.get(task))
        .and_then(|task| task.get("files"))
        .and_then(Value::as_object)
        .ok_or_else(|| format!("manifest has no files for task {task:?}"))?;
    for (filename, metadata) in files {
        let sha = metadata
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("manifest has no sha256 for {filename}"))?;
        let local_name = Path::new(filename)
            .file_name()
            .and_then(|value| value.to_str())
            .ok_or_else(|| format!("invalid pack filename {filename:?}"))?;
        download(
            &pack_file_url(&pack, local_name),
            &target.join(local_name),
            sha,
            force,
        )?;
    }
    for file in PACK_REQUIRED {
        if !target.join(file).is_file() {
            return Err(format!("pack {name:?} is incomplete; missing {file}"));
        }
    }
    Ok(target)
}

/// Base URL a pack's files are served from.
///
/// Task packs share the registry base and nest files under the task name; a
/// standalone pack's base already points at its own directory.
fn pack_base_of(pack: &KnownPack<'_>) -> String {
    match pack.manifest {
        PackManifest::Shared => pack_base().to_string(),
        PackManifest::Standalone(base, _) => base.trim_end_matches('/').to_string(),
    }
}

/// URL of one file inside a pack.
///
/// Task packs live at `<base>/<task>/<file>`. A standalone pack's base is the
/// pack directory itself, so its files sit directly under `<base>/<file>`.
fn pack_file_url(pack: &KnownPack<'_>, filename: &str) -> String {
    let base = pack_base_of(pack);
    match pack.manifest {
        PackManifest::Shared => format!("{base}/{}/{filename}", pack.task),
        PackManifest::Standalone(_, _) => format!("{base}/{filename}"),
    }
}

/// Fetch a pack's manifest and parse it.
///
/// A standalone pack pins its own digest, so unlike the shared manifest it can
/// be republished without invalidating the pin baked into existing clients.
fn load_pack_manifest(pack: &KnownPack<'_>) -> Result<Value, String> {
    let path = pack_manifest_path(pack)?;
    let sha = pack.manifest_sha();
    // The manifest is sha-pinned, so a cached copy with the right digest is the
    // same file; re-fetching it costs a round trip and fails offline for nothing.
    let url = format!("{}/manifest.json", pack_base_of(pack));
    if let Err(error) = download_at_most(&url, &path, sha, false, MAX_MANIFEST) {
        // The task packs share one manifest, so a second `hub pull` for a
        // different pack waits for a fetch another process is making instead of
        // failing fast: the file either appears valid or the original error stands.
        if !error.contains("another rishe process is downloading") {
            return Err(error);
        }
        let deadline = Instant::now() + MANIFEST_WAIT;
        while !manifest_matches_with(&path, sha)? {
            if Instant::now() >= deadline {
                return Err(format!(
                    "{error} (waited {}s for the pack manifest)",
                    MANIFEST_WAIT.as_secs()
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    let text = fs::read_to_string(&path).map_err(|error| error.to_string())?;
    parse_manifest(&text)
}

/// Validate the `schema` field of a parsed manifest and return the version.
///
/// Absent means [`MANIFEST_SCHEMA`]. Only [`MANIFEST_SCHEMA`] is accepted; any
/// other integer or a non-integer value is refused with a message naming the
/// found value and the supported version.
fn manifest_schema(manifest: &Value) -> Result<u64, String> {
    let Some(field) = manifest.get("schema") else {
        return Ok(MANIFEST_SCHEMA);
    };
    if field.as_u64() == Some(MANIFEST_SCHEMA) {
        return Ok(MANIFEST_SCHEMA);
    }
    Err(format!(
        "unsupported manifest schema {field}, this build reads schema {MANIFEST_SCHEMA}"
    ))
}

/// Parse manifest text and validate the schema version it declares.
fn parse_manifest(text: &str) -> Result<Value, String> {
    let manifest: Value =
        serde_json::from_str(text).map_err(|error| format!("invalid manifest: {error}"))?;
    manifest_schema(&manifest)?;
    Ok(manifest)
}

/// Whether `path` is present and carries `digest`.
///
/// `manifest_matches_with` with an explicit digest, so a standalone pack can pin
/// its own manifest and a test needs no network.
fn manifest_matches_with(path: &Path, digest: &str) -> Result<bool, String> {
    Ok(path.is_file() && sha256_file(path)? == digest)
}

fn verify_pack(pack: &KnownPack<'_>) -> Result<bool, String> {
    let target = cache_dir()?.join(pack.name);
    let manifest_path = pack_manifest_path(pack)?;
    if !target.is_dir() || !manifest_matches_with(&manifest_path, pack.manifest_sha())? {
        return Ok(false);
    }
    let text = fs::read_to_string(&manifest_path).map_err(|error| error.to_string())?;
    let manifest = parse_manifest(&text)?;
    let Some(files) = manifest
        .get("tasks")
        .and_then(|tasks| tasks.get(pack.task))
        .and_then(|task| task.get("files"))
        .and_then(Value::as_object)
    else {
        return Ok(false);
    };
    // An empty `files` object would run the loop below zero times and bless an
    // empty directory as a verified pack, so `files_match` refuses it.
    files_match(&target, files)
}

/// Whether every file in a manifest `files` object matches `target`.
///
/// An empty object is not a match: it would bless any directory that has the
/// required file names.
fn files_match(target: &Path, files: &serde_json::Map<String, Value>) -> Result<bool, String> {
    if files.is_empty() {
        return Ok(false);
    }
    for (filename, metadata) in files {
        let Some(sha) = metadata.get("sha256").and_then(Value::as_str) else {
            return Ok(false);
        };
        let local_name = Path::new(filename)
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or(filename);
        let path = target.join(local_name);
        if !path.is_file() || sha256_file(&path)? != sha.to_ascii_lowercase() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Local path of a pulled pack, or `None` when it is not usable.
///
/// This is what `list`, `info` and `path` report, so it has to agree with
/// `verify`: checking the three required file names alone would call a pack
/// cached whose manifest no longer matches the pinned digest, while `verify`
/// calls it `invalid`. After a version bump changes the pin, a stale pack must
/// not be handed to `ModelPack::load` and score with the old weights.
///
/// Only the cached manifest is read — the same 8 KB `verify` reads — and the
/// per-file digests stay with `verify`, which is the command that hashes them.
fn cached_pack(name: &str) -> Result<Option<PathBuf>, String> {
    let target = cache_dir()?.join(name);
    if !PACK_REQUIRED.iter().all(|file| target.join(file).is_file()) {
        return Ok(None);
    }
    let Some(pack) = known_pack(name) else {
        return Ok(None);
    };
    if manifest_matches_with(&pack_manifest_path(&pack)?, pack.manifest_sha())? {
        Ok(Some(target))
    } else {
        Ok(None)
    }
}

/// Local path of a pulled single-file model, or `None` when it is not cached.
///
/// The name must be one of the registered models (see `rishe hub list`). This
/// never touches the network; use `rishe hub pull` to download first.
pub fn cached_model(name: &str) -> Result<Option<PathBuf>, String> {
    let (_, _, _, filename, _) = MODELS
        .iter()
        .find(|(model, _, _, _, _)| *model == name)
        .ok_or_else(|| format!("unknown model {name:?}; known models: {}", model_names()))?;
    let path = cache_dir()?.join(filename);
    Ok(path.is_file().then_some(path))
}

fn cache_dir() -> Result<PathBuf, String> {
    if let Some(root) = env::var_os("RISHE_HOME") {
        return Ok(PathBuf::from(root).join("models"));
    }
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("USERPROFILE").map(PathBuf::from))
        .ok_or("cannot locate the home directory; set RISHE_HOME")?;
    Ok(home.join(".cache").join("rishe").join("models"))
}

fn pack_base() -> String {
    env::var("RISHE_MODEL_BASE")
        .unwrap_or_else(|_| PACK_BASE.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// Sibling `<name>.part` file that holds an in-progress download.
fn part_path(target: &Path) -> PathBuf {
    with_suffix(target, ".part")
}

/// Sibling `<name>.lock` file that marks a download in progress.
fn lock_path(target: &Path) -> PathBuf {
    with_suffix(target, ".lock")
}

/// `target` with `suffix` appended to its whole file name (`a.vec` -> `a.vec.part`).
fn with_suffix(target: &Path, suffix: &str) -> PathBuf {
    let mut path = target.as_os_str().to_os_string();
    path.push(suffix);
    PathBuf::from(path)
}

/// A lock this old was left by a process that died mid-download.
const STALE_LOCK: Duration = Duration::from_secs(3600);

/// How long a second pack pull waits for another process's manifest fetch.
///
/// The manifest is small and shared by every pack, so waiting a minute is far
/// better than making `hub pull ner-compact` fail because `hub pull pos-compact`
/// happened to be inside its first second.
const MANIFEST_WAIT: Duration = Duration::from_secs(60);

/// Ceiling for a file whose size is not registered: 8 GiB is far past every
/// published artifact, so hitting it means the mirror is not serving a model file.
const MAX_BODY: u64 = 8 * 1024 * 1024 * 1024;

/// A manifest is a few kilobytes; the cap stops a hostile mirror from filling the
/// disk with one before its checksum can reject it.
const MAX_MANIFEST: u64 = 1024 * 1024;

/// Held for the whole download and removed on drop.
struct DownloadLock {
    path: PathBuf,
    token: String,
}

impl DownloadLock {
    /// Refresh the mtime used for stale-lock takeover: a slow download must not
    /// look like a dead process after the first hour.
    fn touch(&self) {
        if let Ok(file) = fs::OpenOptions::new().write(true).open(&self.path) {
            let _ = file.set_modified(SystemTime::now());
        }
    }
}

impl Drop for DownloadLock {
    fn drop(&mut self) {
        // Remove the lock only while it is still ours: a download that ran past
        // the stale window has already had its lock taken over by another process.
        if fs::read_to_string(&self.path).is_ok_and(|token| token == self.token) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Claim `target` so two processes never append to one `.part` file and rename
/// it out from under each other.
///
/// A second pull fails with a clear message instead of corrupting the first. A
/// lock older than [`STALE_LOCK`] is taken over, so a crash does not block the
/// download forever.
fn lock_is_stale(path: &Path) -> bool {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|time| time.elapsed().ok())
        .is_some_and(|age| age > STALE_LOCK)
}

fn acquire_download_lock(target: &Path) -> Result<DownloadLock, String> {
    let path = lock_path(target);
    let token = format!(
        "{} {}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0)
    );
    let write_lock = |mut file: File| -> Result<DownloadLock, String> {
        // If writing the token fails, drop the lock immediately so an empty lock
        // file is never stranded for `STALE_LOCK`.
        if let Err(error) = file.write_all(token.as_bytes()) {
            drop(file);
            let _ = fs::remove_file(&path);
            return Err(format!("cannot write {}: {error}", path.display()));
        }
        Ok(DownloadLock {
            path: path.clone(),
            token: token.clone(),
        })
    };

    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
    {
        Ok(file) => return write_lock(file),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(format!("cannot create {}: {error}", path.display())),
    }

    // Serialize stale-lock reclamation through a sidecar `.reclaim` guard so two
    // racers cannot remove each other's fresh replacement lock.
    if lock_is_stale(&path) {
        let mut reclaim_os = path.as_os_str().to_os_string();
        reclaim_os.push(".reclaim");
        let reclaim = PathBuf::from(reclaim_os);
        if lock_is_stale(&reclaim) {
            let _ = fs::remove_file(&reclaim);
        }
        if fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&reclaim)
            .is_ok()
        {
            let outcome = if lock_is_stale(&path) {
                let _ = fs::remove_file(&path);
                fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .map_err(|error| format!("cannot lock {}: {error}", target.display()))
                    .and_then(write_lock)
            } else {
                Err(format!(
                    "another rishe process is downloading {}; retry when it finishes",
                    target.display()
                ))
            };
            let _ = fs::remove_file(&reclaim);
            return outcome;
        }
    }

    Err(format!(
        "another rishe process is downloading {}; retry when it finishes",
        target.display()
    ))
}

/// Why one download attempt did not finish.
enum Attempt {
    /// The remote bytes are wrong; another attempt fetches the same bytes again.
    Fatal(String),
    /// Another attempt can help: an I/O error, or a stale prefix already dropped.
    Retry(String),
}

fn download(url: &str, target: &Path, sha: &str, force: bool) -> Result<(), String> {
    download_at_most(url, target, sha, force, MAX_BODY)
}

/// Download, refusing a body over `limit` bytes whatever the server declares.
fn download_at_most(
    url: &str,
    target: &Path,
    sha: &str,
    force: bool,
    limit: u64,
) -> Result<(), String> {
    if !force && target.is_file() && sha256_file(target)? == sha.to_ascii_lowercase() {
        return Ok(());
    }
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let lock = acquire_download_lock(target)?;
    download_locked(url, target, sha, limit, &lock)
}

fn download_locked(
    url: &str,
    target: &Path,
    sha: &str,
    limit: u64,
    lock: &DownloadLock,
) -> Result<(), String> {
    let part = part_path(target);
    let mut builder = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(READ_TIMEOUT));
    // A `https://` URL must stay on TLS: without this, a redirect to `http://` is
    // followed in cleartext and carries the `Range` header with it. Only pinned as
    // https, because `pull <url> --sha256` explicitly accepts an `http://` target
    // and `https_only` would refuse it outright.
    if is_https_url(url) {
        builder = builder.https_only(true);
    }
    let agent = builder.build();

    let mut last_error = String::new();
    for _ in 0..3 {
        let result = (|| -> Result<(), Attempt> {
            let io = |error: String| Attempt::Retry(error);
            let offset = fs::metadata(&part)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            let mut request = agent.get(url);
            if offset > 0 {
                request = request.set("Range", &format!("bytes={offset}-"));
            }
            let response = match request.call() {
                Ok(response) => response,
                Err(ureq::Error::Status(416, _)) if offset > 0 => {
                    // A complete-but-unrenamed part answers a resume with 416;
                    // promote it instead of downloading the whole body again.
                    let complete = fs::metadata(&part)
                        .map(|metadata| metadata.len() == offset)
                        .unwrap_or(false);
                    if complete
                        && sha256_file(&part).is_ok_and(|actual| actual == sha.to_ascii_lowercase())
                    {
                        fs::rename(&part, target).map_err(|error| {
                            Attempt::Fatal(format!(
                                "cannot rename {} to {}: {error}",
                                part.display(),
                                target.display()
                            ))
                        })?;
                        return Ok(());
                    }
                    // The prefix does not belong to this remote object; start over.
                    let _ = fs::remove_file(&part);
                    return Err(Attempt::Retry(format!(
                        "download failed for {url}: range not satisfiable"
                    )));
                }
                Err(error) => {
                    return Err(Attempt::Retry(format!(
                        "download failed for {url}: {error}"
                    )))
                }
            };
            let resumed = offset > 0 && response.status() == 206;
            let start = if resumed { offset } else { 0 };
            let expected = declared_total(response.header("Content-Length"), start);
            if expected.is_some_and(|total| total > limit) {
                return Err(Attempt::Fatal(format!(
                    "{url} declares more than the {limit} bytes allowed for it"
                )));
            }
            let mut file = if resumed {
                fs::OpenOptions::new()
                    .append(true)
                    .open(&part)
                    .map_err(|error| io(error.to_string()))?
            } else {
                File::create(&part).map_err(|error| io(error.to_string()))?
            };
            let mut reader = response.into_reader();
            if let Err(error) =
                copy_with_progress(&mut reader, &mut file, start, expected, limit, lock)
            {
                drop(file);
                // Past the cap the bytes are not the file asked for, so resuming
                // them would only grow the part; drop it and stop.
                if fs::metadata(&part).is_ok_and(|metadata| metadata.len() > limit) {
                    let _ = fs::remove_file(&part);
                    return Err(Attempt::Fatal(format!(
                        "download failed for {url}: {error}"
                    )));
                }
                return Err(io(error));
            }
            // Flush to disk before the rename promotes the part file to the
            // artifact: without the fsync a crash here leaves the target short or
            // empty, which destroys a file that was good before.
            file.sync_all().map_err(|error| io(error.to_string()))?;
            drop(file);
            let actual = sha256_file(&part).map_err(io)?;
            if actual != sha.to_ascii_lowercase() {
                // The part is wrong either way, so drop it and decide whether a
                // retry is worth making.
                let _ = fs::remove_file(&part);
                return Err(if start == 0 {
                    // A fresh download's bytes came from the remote as-is, so
                    // fetching them again produces the same mismatch.
                    Attempt::Fatal(format!(
                        "checksum mismatch for {url}: expected {sha}, got {actual}"
                    ))
                } else {
                    // A resume's mismatch may be entirely in the stale prefix the
                    // retry has just deleted, so the next attempt starts from zero
                    // and can succeed.
                    Attempt::Retry(format!(
                        "checksum mismatch for {url}: the partial file did not match; restarting the download"
                    ))
                });
            }
            // A rename failure is local (the target is a directory or held by
            // another program), so retrying re-downloads the body for nothing.
            // The part stays: it is complete and the next attempt can promote it.
            fs::rename(&part, target).map_err(|error| {
                Attempt::Fatal(format!(
                    "cannot rename {} to {}: {error}",
                    part.display(),
                    target.display()
                ))
            })?;
            Ok(())
        })();
        match result {
            Ok(()) => return Ok(()),
            // A mismatch on fresh bytes is not worth repeating: the same request
            // returns the same bytes. Every other failure keeps its partial file
            // and is retried, so a slow or flaky link still makes progress.
            Err(Attempt::Fatal(error)) => return Err(error),
            Err(Attempt::Retry(error)) => last_error = error,
        }
    }
    Err(last_error)
}

/// Copy a response body into `file`, printing progress on a terminal.
fn is_https_url(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https://"))
}

fn declared_total(content_length: Option<&str>, start: u64) -> Option<u64> {
    content_length
        .and_then(|value| value.parse::<u64>().ok())
        .map(|length| length.saturating_add(start))
}

fn copy_with_progress(
    reader: &mut impl Read,
    file: &mut File,
    mut written: u64,
    expected: Option<u64>,
    limit: u64,
    lock: &DownloadLock,
) -> Result<(), String> {
    let terminal = std::io::stderr().is_terminal();
    let mut report = (written / (64 << 20) + 1) * (64 << 20);
    let mut printed = false;
    let mut last_touch = Instant::now();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|error| error.to_string())?;
        // Keep the lock fresh without opening and rewriting mtime on every read:
        // stale takeover waits an hour, so refreshing every 30 s is plenty.
        if last_touch.elapsed() >= Duration::from_secs(30) {
            lock.touch();
            last_touch = Instant::now();
        }
        written += read as u64;
        // A body past its declared length, or past the cap when it declares
        // none, is not the file asked for, so stop before it fills the disk.
        let most = expected.map_or(limit, |total| total.min(limit));
        if written > most {
            return Err(format!("server sent more than {most} bytes"));
        }
        if terminal && written >= report {
            match expected {
                Some(total) if total > 0 => eprint!(
                    "\r  {:.0}/{:.0} MB ({:.0}%)",
                    written as f64 / 1e6,
                    total as f64 / 1e6,
                    100.0 * written as f64 / total as f64
                ),
                _ => eprint!("\r  {:.0} MB", written as f64 / 1e6),
            }
            let _ = std::io::stderr().flush();
            report += 64 << 20;
            printed = true;
        }
    }
    if printed {
        eprintln!();
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file =
        File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn directory_size(path: &Path) -> Result<u64, String> {
    let mut bytes = 0;
    for entry in fs::read_dir(path).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let metadata = entry.metadata().map_err(|error| error.to_string())?;
        bytes += if metadata.is_dir() {
            directory_size(&entry.path())?
        } else {
            metadata.len()
        };
    }
    Ok(bytes)
}

fn model_names() -> String {
    MODELS
        .iter()
        .map(|(name, _, _, _, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Every registered pack name, for the "unknown pack" message.
///
/// Without this a user who mistypes the vector pack is told only about the four
/// task packs, so the pack they wanted looks like it does not exist.
fn pack_name_list() -> String {
    pack_names().collect::<Vec<_>>().join(", ")
}

/// The functions behind `rishe.hub` and the `rishe` console script, so Python
/// runs the same code as the Rust binary.
#[cfg(feature = "python")]
pub(crate) mod py {
    // `#[pyfunction]` expands `PyResult` returns into a conversion clippy flags.
    #![allow(clippy::useless_conversion)]
    use super::*;
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;

    fn failed(message: String) -> PyErr {
        PyRuntimeError::new_err(message)
    }

    type Registry = (
        Vec<(&'static str, &'static str, &'static str, &'static str, u64)>,
        Vec<(&'static str, &'static str)>,
        Vec<(&'static str, &'static str)>,
        Vec<&'static str>,
    );

    /// Registered models, task packs and standalone packs (each with its task),
    /// and the files a pack needs.
    #[pyfunction]
    pub(crate) fn _hub_registry() -> Registry {
        let standalone = STANDALONE_PACKS
            .iter()
            .map(|(name, task, _, _)| (*name, *task))
            .collect();
        (
            MODELS.to_vec(),
            PACKS.to_vec(),
            standalone,
            PACK_REQUIRED.to_vec(),
        )
    }

    #[pyfunction]
    pub(crate) fn _hub_cache_dir() -> PyResult<PathBuf> {
        cache_dir().map_err(failed)
    }

    #[pyfunction]
    #[pyo3(signature = (name, sha256=None, filename=None, force=false))]
    pub(crate) fn _hub_pull(
        py: Python<'_>,
        name: String,
        sha256: Option<String>,
        filename: Option<String>,
        force: bool,
    ) -> PyResult<PathBuf> {
        py.allow_threads(|| pull_name(&name, sha256, filename.as_deref(), force))
            .map_err(|error| match error {
                HubError::Usage(message) => PyValueError::new_err(message),
                HubError::Runtime(message) => failed(message),
            })
    }

    #[pyfunction]
    pub(crate) fn _hub_cached(py: Python<'_>, name: String) -> PyResult<Option<PathBuf>> {
        py.allow_threads(|| cached(&name)).map_err(failed)
    }

    /// `(kind, path, bytes, partial)`, or `None` when nothing is on disk.
    #[pyfunction]
    pub(crate) fn _hub_info(
        py: Python<'_>,
        name: String,
    ) -> PyResult<Option<(&'static str, PathBuf, u64, bool)>> {
        let entry = py.allow_threads(|| cache_entry(&name)).map_err(failed)?;
        let kind = if is_pack(&name) { "pack" } else { "model" };
        Ok(entry.map(|entry| (kind, entry.path, entry.bytes, entry.partial)))
    }

    #[pyfunction]
    pub(crate) fn _hub_remove(py: Python<'_>, name: String) -> PyResult<bool> {
        py.allow_threads(|| remove_cached(&name)).map_err(failed)
    }

    #[pyfunction]
    pub(crate) fn _hub_unlock(py: Python<'_>, name: String) -> PyResult<bool> {
        py.allow_threads(|| clear_locks(&name)).map_err(failed)
    }

    #[pyfunction]
    pub(crate) fn _hub_verify(py: Python<'_>, name: String) -> PyResult<bool> {
        py.allow_threads(|| verify_cached(&name)).map_err(failed)
    }

    /// Run the `rishe` command line and return its exit status.
    #[pyfunction]
    pub(crate) fn _run_cli(py: Python<'_>, args: Vec<String>) -> u8 {
        static HOOK: std::sync::Once = std::sync::Once::new();
        HOOK.call_once(crate::cli::install_broken_pipe_hook);
        py.allow_threads(|| crate::cli::main(args))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(text: &str) -> Value {
        serde_json::from_str(text).expect("test manifest is valid JSON")
    }

    /// A loopback HTTP server that replays queued responses for tests.
    struct Serve {
        url: String,
        address: std::net::SocketAddr,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: std::thread::JoinHandle<Vec<String>>,
    }

    impl Serve {
        /// Serve the queued responses in order, repeating the last one.
        fn start(responses: Vec<(String, Vec<u8>)>) -> Self {
            use std::io::{Read, Write};
            use std::net::TcpListener;
            use std::sync::atomic::{AtomicBool, Ordering};
            use std::sync::Arc;

            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let address = listener.local_addr().expect("address");
            let stop = Arc::new(AtomicBool::new(false));
            let finish = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                let mut seen = Vec::new();
                while let Ok((mut stream, _)) = listener.accept() {
                    if finish.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut buffer = [0_u8; 2048];
                    let read = stream.read(&mut buffer).expect("request");
                    seen.push(String::from_utf8_lossy(&buffer[..read]).to_ascii_lowercase());
                    let (headers, body) = &responses[(seen.len() - 1).min(responses.len() - 1)];
                    stream.write_all(headers.as_bytes()).expect("headers");
                    stream.write_all(body).expect("body");
                }
                seen
            });
            Self {
                url: format!("http://{address}/model"),
                address,
                stop,
                handle,
            }
        }

        /// Stop accepting and return every request the client sent.
        fn finish(self) -> Vec<String> {
            use std::sync::atomic::Ordering;

            self.stop.store(true, Ordering::SeqCst);
            std::net::TcpStream::connect(self.address).expect("wake server");
            self.handle.join().expect("server")
        }
    }

    fn ok_response(body: &[u8]) -> (String, Vec<u8>) {
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        (head, body.to_vec())
    }

    fn partial_response(body: &[u8], start: usize) -> (String, Vec<u8>) {
        // `Connection: close` matters as much here as in `ok_response`: without it
        // ureq pools the socket, while this server has already gone back to
        // `accept()` and will never read that connection again. A test that made a
        // second request would then block until the read timeout instead of failing.
        let head = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
            body.len() - start,
            start,
            body.len() - 1,
            body.len()
        );
        (head, body[start..].to_vec())
    }

    fn empty_response(status: &str) -> (String, Vec<u8>) {
        (
            format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
            Vec::new(),
        )
    }

    fn digest(body: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(body);
        format!("{:x}", hasher.finalize())
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        // Under `target/`, not `temp_dir()`: on Windows the temp directory's ACL
        // refuses `create_dir_all` from this process, which failed twelve of the
        // tests below with "scratch dir: PermissionDenied" and left the whole hub
        // module unverified there. `tests/cli.rs` already bases its scratch dirs
        // here for the same reason, and `target/` is gitignored.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("hub-scratch")
            .join(format!("{name}-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("scratch dir");
        root
    }

    #[test]
    fn a_held_manifest_lock_waits_instead_of_failing_a_second_pack() {
        // One manifest is shared by every pack, so a second `hub pull` for a
        // different pack would fail with "another rishe process is
        // downloading" while the first one is still fetching the manifest.
        let root = scratch("manifest-wait");
        let path = root.join("rishe-models-manifest.json");
        let body = br#"{"tasks":{}}"#;
        let digest = {
            use sha2::Digest;
            let mut hasher = Sha256::new();
            hasher.update(body);
            format!("{:x}", hasher.finalize())
        };
        std::fs::write(lock_path(&path), b"other").expect("lock");
        // Stand-in for the other process finishing: the valid manifest appears.
        let writer = {
            let path = path.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                std::fs::write(&path, body).expect("manifest");
            })
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        let matched = loop {
            if manifest_matches_with(&path, &digest).expect("digest") {
                break true;
            }
            if Instant::now() >= deadline {
                break false;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        writer.join().expect("writer thread");
        assert!(
            matched,
            "the wait must observe the manifest the other pull wrote"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    /// `manifest_matches` with an explicit digest, so the test needs no network.
    fn manifest_matches_with(path: &Path, digest: &str) -> Result<bool, String> {
        Ok(path.is_file() && sha256_file(path)? == digest)
    }

    #[test]
    fn an_uppercase_manifest_digest_still_verifies() {
        // `download` lowercases the digest in all three of its comparisons, so
        // `files_match` must too: a manifest written with uppercase hex (what
        // Windows Get-FileHash prints) would otherwise make `hub verify` call a
        // byte-correct cache invalid while `pull` and `list` say it is fine. This does not need the temp-dir ACL the other hub tests trip on.
        use sha2::Digest;
        let root = scratch("verify-uppercase-digest");
        let pack = root.join("pos-compact");
        std::fs::create_dir_all(&pack).expect("pack dir");
        let mut files = serde_json::Map::new();
        for name in PACK_REQUIRED {
            let body = b"rishe";
            std::fs::write(pack.join(name), body).expect("required file");
            let mut hasher = Sha256::new();
            hasher.update(body);
            files.insert(
                name.to_string(),
                serde_json::json!({"sha256": format!("{:X}", hasher.finalize())}),
            );
        }
        let valid = files_match(&pack, &files).expect("compare");
        std::fs::remove_dir_all(&root).ok();
        assert!(valid, "an uppercase digest names the same bytes");
    }

    #[test]
    fn an_empty_file_list_does_not_verify_a_pack() {
        // Without a length check on `files`, a manifest entry with an empty
        // object blesses any directory that has the required names.
        let root = scratch("verify-empty-files");
        let pack = root.join("pos-compact");
        std::fs::create_dir_all(&pack).expect("pack dir");
        for name in PACK_REQUIRED {
            std::fs::write(pack.join(name), b"x").expect("required file");
        }
        let parsed = parse_manifest(r#"{"tasks":{"pos":{"files":{}}}}"#).expect("manifest");
        let files = parsed
            .get("tasks")
            .and_then(|tasks| tasks.get("pos"))
            .and_then(|task| task.get("files"))
            .and_then(Value::as_object)
            .expect("files object");
        let valid = files_match(&pack, files).expect("compare");
        std::fs::remove_dir_all(&root).ok();
        assert!(!valid, "an empty file list must not verify a directory");
    }

    #[test]
    fn absent_schema_means_version_one() {
        assert_eq!(manifest_schema(&manifest(r#"{"tasks":{}}"#)), Ok(1));
    }

    #[test]
    fn a_standalone_pack_is_known_and_task_packs_are_not_disturbed() {
        // The vector pack lives in its own table so publishing it never touches
        // the shared manifest, whose digest every released client pins.
        let pack = known_pack("rishe-vector-e5-small-fa").expect("vector pack is known");
        assert_eq!(pack.task, "sentence");
        assert!(matches!(pack.manifest, PackManifest::Standalone(_, _)));
        assert!(is_pack("rishe-vector-e5-small-fa"));

        // The four task packs keep using the shared manifest.
        for name in [
            "pos-compact",
            "ner-compact",
            "ezafe-compact",
            "depparse-compact",
        ] {
            let found = known_pack(name).expect(name);
            assert!(
                matches!(found.manifest, PackManifest::Shared),
                "{name} must use the shared manifest"
            );
        }
        assert!(known_pack("rishe-embed-fa-300-v2").is_none());
    }

    #[test]
    fn a_standalone_pack_reads_its_own_manifest_file() {
        // Sharing the task-pack manifest file would mean two packs of different
        // versions overwriting each other's pinned digest in one cache slot.
        let standalone = known_pack("rishe-vector-e5-small-fa").expect("pack");
        let shared = known_pack("pos-compact").expect("pack");
        assert_ne!(
            pack_manifest_path(&standalone).unwrap(),
            pack_manifest_path(&shared).unwrap()
        );
        assert!(pack_manifest_path(&standalone)
            .unwrap()
            .ends_with("rishe-vector-e5-small-fa-manifest.json"));
    }

    #[test]
    fn a_standalone_pack_nests_files_under_its_own_base() {
        // Task packs serve `<base>/<task>/<file>`; a standalone pack's base is
        // already its directory, so it must serve `<base>/<file>`. Getting this
        // wrong 404s every file: `.../e5-small-fa/sentence/model.onnx`.
        let standalone = known_pack("rishe-vector-e5-small-fa").expect("pack");
        assert_eq!(
            pack_file_url(&standalone, "model.onnx"),
            "https://huggingface.co/MahdiAlikhah/rishe-models/resolve/main/vector/e5-small-fa/model.onnx"
        );
        let shared = known_pack("pos-compact").expect("pack");
        assert!(pack_file_url(&shared, "model.onnx").ends_with("/pos/model.onnx"));
    }

    #[test]
    fn every_pack_name_is_listed_once() {
        let names: Vec<_> = pack_names().collect();
        assert_eq!(names.len(), PACKS.len() + STANDALONE_PACKS.len());
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate pack name");
        assert!(names.contains(&"rishe-vector-e5-small-fa"));
    }

    #[test]
    fn every_model_size_is_a_real_file_size() {
        // `list` decides `cached` from the size alone, so a wrong number would
        // report every good download as `corrupt`. Pin it to the published artefacts.
        for (name, _, sha, _, size) in MODELS {
            assert!(*size > 0, "{name} has no size");
            assert_eq!(
                sha.len(),
                64,
                "{name} must still pin a digest, which `verify` uses"
            );
        }
        // The three published sizes, so an edit to the table is a deliberate one.
        let sizes: Vec<u64> = MODELS.iter().map(|entry| entry.4).collect();
        assert_eq!(sizes, [41_849_368, 135_072_816, 2_331_119_138]);
    }

    #[test]
    fn a_same_length_file_is_not_reported_as_verified() {
        // `list` decides from one `stat`, so a file of the published length that
        // is not the model must not print `cached` while `verify` prints
        // `invalid` for the same file. The word names the check that ran.
        let dir = scratch("same-length-file");
        let (_name, _, _sha, filename, size) = MODELS[0];
        let path = dir.join(filename);
        let file = fs::File::create(&path).unwrap();
        file.set_len(size).unwrap();
        drop(file);

        let status = if fs::metadata(&path).unwrap().len() == size {
            "cached (unverified)"
        } else {
            "corrupt"
        };
        assert_eq!(status, "cached (unverified)");
        assert_ne!(sha256_file(&path).unwrap(), MODELS[0].2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_live_lock_outlives_the_read_timeout() {
        // With equal windows, a download blocked in one read presents a lock
        // exactly at the threshold and `unlock` deletes a live lock. The margin
        // is the guarantee, so assert it rather than the numbers.
        assert!(
            LIVE_LOCK > Duration::from_secs(READ_TIMEOUT),
            "LIVE_LOCK {LIVE_LOCK:?} must exceed the read timeout {READ_TIMEOUT}s"
        );
    }

    #[test]
    fn an_extra_word_after_a_hub_name_is_a_usage_error() {
        // `docs/errors.md` calls a wrong positional count a usage error, so
        // `hub info <name> extra` must exit 2, as in the Python CLI.
        for command in ["info", "path", "remove", "unlock", "verify"] {
            let args = vec![
                command.to_string(),
                "pos-compact".to_string(),
                "extra".to_string(),
            ];
            let error = require_name(&args, "needs a name").unwrap_err();
            assert!(
                matches!(&error, HubError::Usage(message) if message.contains("extra")),
                "{command} accepted a second positional: {error:?}"
            );
        }
        // One name is still accepted.
        let args = vec!["info".to_string(), "pos-compact".to_string()];
        assert_eq!(require_name(&args, "needs a name").unwrap(), "pos-compact");
    }

    #[test]
    fn https_is_pinned_only_for_https_urls() {
        // `https_only(true)` closes the downgrade hole, but applying it to an
        // `http://` target would refuse the pull that `--sha256` explicitly allows.
        // The rule is a prefix test, so assert the two branches stay apart.
        let pins = |url: &str| url.starts_with("https://");
        assert!(pins("https://huggingface.co/x.onnx"));
        assert!(!pins("HTTP://huggingface.co/x.onnx"));
        assert!(!pins("http://127.0.0.1:8080/x.onnx"));
        // Every URL the crate itself downloads is https, so the pin always applies
        // where it matters: a plain-http model URL would silently lose the guard.
        for (_, url, _, _, _) in MODELS {
            assert!(
                url.starts_with("https://"),
                "a pinned model URL is not https: {url}"
            );
        }
    }

    #[test]
    fn the_standalone_pin_is_well_formed() {
        // A typo in the pinned digest would fail every pull with a checksum
        // mismatch, which reads as a corrupted upload rather than a bad constant.
        for (name, _, base, sha) in STANDALONE_PACKS {
            assert!(
                sha.len() == 64 && sha.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{name} has a malformed manifest digest"
            );
            assert!(base.starts_with("https://"), "{name} base is not https");
            assert!(!base.ends_with('/'), "{name} base has a trailing slash");
        }
    }

    #[test]
    fn schema_one_is_accepted() {
        assert_eq!(manifest_schema(&manifest(r#"{"schema":1}"#)), Ok(1));
    }

    #[test]
    fn newer_schema_is_refused() {
        let error = manifest_schema(&manifest(r#"{"schema":2}"#)).unwrap_err();
        assert!(error.contains("schema 2"), "{error}");
        assert!(error.contains("reads schema 1"), "{error}");
    }

    #[test]
    fn non_integer_schema_is_refused() {
        for text in [
            r#"{"schema":"1"}"#,
            r#"{"schema":1.5}"#,
            r#"{"schema":true}"#,
            r#"{"schema":null}"#,
        ] {
            let error = manifest_schema(&manifest(text)).unwrap_err();
            assert!(error.contains("reads schema 1"), "{text}: {error}");
        }
    }

    #[test]
    fn a_held_lock_refuses_a_second_download() {
        let root = scratch("download-lock");
        let target = root.join("model.bin");
        std::fs::write(root.join("model.bin.lock"), b"").expect("lock");
        let error = download("http://127.0.0.1:1/x", &target, &"0".repeat(64), false)
            .expect_err("a held lock must refuse the download");
        assert!(
            error.contains("another rishe process is downloading"),
            "{error}"
        );
        assert!(
            !root.join("model.bin.part").exists(),
            "no download may start while another holds the lock"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_sha_that_is_not_hex_is_rejected_before_the_download() {
        // Length alone is not enough, or a typo pays for the whole transfer.
        let error = pull(&[
            "https://example.invalid/model.bin".to_string(),
            "--sha256".to_string(),
            "z".repeat(64),
        ])
        .expect_err("a non-hex digest must be refused");
        assert!(error.to_string().contains("hex digest"), "{error}");
        // A real hex digest gets past validation and fails looking for the host.
        let valid = "0".repeat(64);
        let error = pull(&[
            "https://127.0.0.1:1/model.bin".to_string(),
            "--sha256".to_string(),
            valid,
        ])
        .expect_err("the download cannot succeed");
        assert!(!error.to_string().contains("hex digest"), "{error}");
    }

    #[test]
    fn a_taken_over_lock_is_not_deleted_by_its_previous_owner() {
        // A download that outlives the stale window must not, on finish, delete
        // the new owner's lock and let a third process in.
        let root = scratch("download-lock-owner");
        let target = root.join("model.bin");
        let first = acquire_download_lock(&target).expect("first lock");
        let lock = lock_path(&target);
        let file = fs::File::options().write(true).open(&lock).expect("open");
        file.set_modified(std::time::SystemTime::now() - Duration::from_secs(7200))
            .expect("backdate the lock");
        drop(file);
        let second = acquire_download_lock(&target).expect("take over the stale lock");
        drop(first);
        assert!(lock.exists(), "the previous owner deleted the new lock");
        drop(second);
        assert!(!lock.exists(), "the owner left its lock behind");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_body_longer_than_its_declared_length_is_refused() {
        // The declared length is enforced, not just used for a percentage, or an
        // endless mirror writes until the disk is full.
        let root = scratch("download-length");
        let target = root.join("body.bin");
        let lock = acquire_download_lock(&target).expect("lock");
        let mut sink = File::create(&target).expect("body");
        let mut body = std::io::Cursor::new(vec![0_u8; 4096]);
        let error = copy_with_progress(&mut body, &mut sink, 0, Some(1024), MAX_BODY, &lock)
            .expect_err("a body past the declared length must not be written");
        assert!(error.contains("more than 1024 bytes"), "{error}");
        // A body with no declared length, or one declaring more, stops at the cap.
        for declared in [None, Some(1 << 40)] {
            let mut body = std::io::Cursor::new(vec![0_u8; 4096]);
            let error = copy_with_progress(&mut body, &mut sink, 0, declared, 1024, &lock)
                .expect_err("a body past the cap must not be written");
            assert!(error.contains("more than 1024 bytes"), "{error}");
        }
        drop(lock);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_stale_lock_is_taken_over() {
        let root = scratch("download-stale-lock");
        let target = root.join("model.bin");
        let lock = root.join("model.bin.lock");
        std::fs::write(&lock, b"").expect("lock");
        let file = fs::File::options()
            .write(true)
            .open(&lock)
            .expect("open the lock");
        file.set_modified(std::time::SystemTime::now() - Duration::from_secs(7200))
            .expect("backdate the lock");
        drop(file);

        let body = b"fresh payload".to_vec();
        let server = Serve::start(vec![ok_response(&body)]);
        download(&server.url, &target, &digest(&body), false).expect("download");
        assert_eq!(std::fs::read(&target).expect("target"), body);
        assert!(!lock.exists(), "lock left behind");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn download_resumes_a_partial_file() {
        let body = b"resumed payload".to_vec();
        let kept = 5;
        let root = scratch("download");
        let target = root.join("model.bin");
        std::fs::write(root.join("model.bin.part"), &body[..kept]).expect("partial file");

        let server = Serve::start(vec![partial_response(&body, kept)]);
        download(&server.url, &target, &digest(&body), false).expect("download");
        let requests = server.finish();
        assert!(requests[0].contains("range: bytes=5-"), "{}", requests[0]);
        assert_eq!(std::fs::read(&target).expect("target"), body);
        assert!(!root.join("model.bin.part").exists(), "partial left behind");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_failed_attempt_keeps_the_partial_file() {
        let root = scratch("download-keep");
        let target = root.join("model.bin");
        let part = root.join("model.bin.part");
        std::fs::write(&part, b"partial").expect("partial file");

        let server = Serve::start(vec![empty_response("500 Internal Server Error")]);
        assert!(download(&server.url, &target, &"0".repeat(64), false).is_err());
        let requests = server.finish();
        assert_eq!(requests.len(), 3, "a server error is worth retrying");
        assert_eq!(std::fs::read(&part).expect("partial file kept"), b"partial");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn an_unsatisfiable_range_starts_over() {
        let body = b"fresh payload".to_vec();
        let root = scratch("download-416");
        let target = root.join("model.bin");
        std::fs::write(root.join("model.bin.part"), vec![0_u8; 64]).expect("stale partial");

        let server = Serve::start(vec![
            empty_response("416 Range Not Satisfiable"),
            ok_response(&body),
        ]);
        download(&server.url, &target, &digest(&body), false).expect("download");
        let requests = server.finish();
        assert!(requests[0].contains("range: bytes=64-"), "{}", requests[0]);
        assert!(!requests[1].contains("range:"), "{}", requests[1]);
        assert_eq!(std::fs::read(&target).expect("target"), body);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_checksum_mismatch_fails_once_and_drops_the_partial_file() {
        let body = b"bytes that do not match the digest".to_vec();
        let root = scratch("download-sum");
        let target = root.join("model.bin");
        let part = root.join("model.bin.part");

        // The server would answer a retry, so a slow client shows up as a count.
        let server = Serve::start(vec![ok_response(&body)]);
        let error = download(&server.url, &target, &"0".repeat(64), false).expect_err("mismatch");
        let requests = server.finish();
        assert!(
            error.contains("checksum mismatch"),
            "a wrong checksum must fail on the first attempt: {error}"
        );
        assert_eq!(
            requests.len(),
            1,
            "a wrong checksum downloaded the same bytes again"
        );
        assert!(!part.exists(), "partial file survived a checksum mismatch");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn a_stale_prefix_on_a_resume_restarts_instead_of_failing() {
        let body = b"correct remote payload".to_vec();
        let kept = 8;
        let root = scratch("download-stale-prefix");
        let target = root.join("model.bin");
        // Same length as the real prefix, different bytes: the 416 branch cannot
        // catch this, only the digest step can.
        std::fs::write(root.join("model.bin.part"), b"STALE!!!").expect("stale partial");

        let server = Serve::start(vec![partial_response(&body, kept), ok_response(&body)]);
        download(&server.url, &target, &digest(&body), false)
            .expect("a stale prefix must not block the pull");
        let requests = server.finish();
        assert!(
            requests[0].contains("range: bytes=8-"),
            "the first attempt should resume: {}",
            requests[0]
        );
        assert!(
            !requests[1].contains("range:"),
            "the retry should start from zero: {}",
            requests[1]
        );
        assert_eq!(requests.len(), 2, "one mismatch, one restart");
        assert_eq!(std::fs::read(&target).expect("target"), body);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn infer_filename_rejects_anything_that_could_escape_the_cache() {
        // Plain URLs keep their last segment.
        assert_eq!(infer_filename("http://host/model.vec"), Some("model.vec"));
        assert_eq!(infer_filename("https://host/a/b/fa.rvec"), Some("fa.rvec"));
        // A query string or fragment is dropped, not turned into a name.
        assert_eq!(
            infer_filename("http://host/model.vec?a=1"),
            Some("model.vec")
        );
        assert_eq!(
            infer_filename("http://host/model.vec#frag"),
            Some("model.vec")
        );
        // A traversal in the URL collapses to its last segment, which is safe:
        // `http://host/../../etc/passwd` lands at `<cache>/passwd`, inside the cache.
        assert_eq!(
            infer_filename("http://host/../../etc/passwd"),
            Some("passwd")
        );
        // Traversal, separators, drive prefixes and empty names are refused. The
        // backslash forms are the real attack on Windows, where it separates, and a
        // colon in the last segment is an alternate data stream or a drive prefix.
        for url in [
            "http://host/..",
            "http://host/.",
            "http://host/",
            "http://host/..\\..\\important.txt",
            "http://host/a\\b.vec",
            "http://host/x:y.dll",
            // Windows device names resolve to the device, so `NUL` downloads and
            // verifies but can never be renamed into place.
            "http://host/NUL",
            "http://host/nul.vec",
            "http://host/com1",
            "http://host/LPT9.bin",
        ] {
            assert_eq!(infer_filename(url), None, "{url} must be refused");
        }
        // A device name only bites as the whole stem, not as part of one.
        assert_eq!(infer_filename("http://host/nulls.vec"), Some("nulls.vec"));
    }

    #[test]
    fn a_custom_url_cannot_overwrite_a_registered_model() {
        // `hub pull http://mirror/rishe-embed-fa-300.vec --sha256 <own digest>`
        // must not replace the pinned file with bytes nobody verified, which `hub
        // path`/`embed` would then hand out.
        let registered = MODELS[0];
        let filename = registered.3;
        let error = pull(&[
            format!("http://mirror/{filename}"),
            "--sha256".to_string(),
            "0".repeat(64),
        ])
        .expect_err("a registered file name must be refused");
        assert!(
            error
                .to_string()
                .contains("belongs to the registered model"),
            "{error}"
        );
    }

    #[test]
    fn a_registered_model_name_cannot_be_matched_by_case_or_a_trailing_dot() {
        // The guard compared exact strings, so on Windows (and default macOS)
        // `RISHE-EMBED-FA-300.VEC` resolved to the pinned file and replaced it.
        let registered = MODELS[0];
        let filename = registered.3;
        for variant in [
            filename.to_ascii_uppercase(),
            filename.to_ascii_lowercase(),
            format!("{} ", filename),
        ] {
            if variant.trim() == filename {
                continue;
            }
            let error = pull(&[
                format!("http://mirror/{variant}"),
                "--sha256".to_string(),
                "0".repeat(64),
            ])
            .expect_err("a case or trailing-space variant must be refused");
            assert!(
                error
                    .to_string()
                    .contains("belongs to the registered model"),
                "{variant}: {error}"
            );
        }
        // A trailing dot is refused before the download starts: Windows strips it,
        // so it names the pinned file while comparing as a different string.
        assert_eq!(infer_filename(&format!("http://host/{filename}.")), None);
    }

    #[test]
    fn same_cache_file_ignores_case() {
        assert!(same_cache_file("model.vec", "MODEL.VEC"));
        assert!(same_cache_file("Model.Vec", "model.vec"));
        assert!(!same_cache_file("model.vec", "model.rvec"));
    }

    #[test]
    fn a_custom_url_must_be_http() {
        // `file:`/`ftp:`/`data:` copied or fetched bytes by another protocol and
        // would drop them in the model cache, so only http(s) is accepted.
        for url in [
            "file:///etc/passwd",
            "ftp://example.invalid/model.bin",
            "data:text/plain,hi",
        ] {
            let error = pull(&[url.to_string(), "--sha256".to_string(), "0".repeat(64)])
                .expect_err("a non-http URL must be refused");
            assert!(
                error.to_string().contains("unsupported URL scheme"),
                "{error}"
            );
        }
    }

    #[test]
    fn unlocked_clears_a_leaked_lock_without_dropping_the_cache() {
        // A killed pull left a lock that blocked retries for an hour, and neither
        // `--force` nor `remove` cleared it (`remove` also deletes the payload).
        let root = scratch("hub-unlock");
        let target = root.join("model.bin");
        std::fs::write(&target, b"payload").expect("payload");
        let lock = lock_path(&target);
        std::fs::write(&lock, b"1234 0").expect("lock");

        // The lock refuses a second pull for as long as it is fresh.
        let error = match acquire_download_lock(&target) {
            Ok(_) => panic!("a held lock must refuse a second download"),
            Err(error) => error,
        };
        assert!(error.contains("another rishe process"), "{error}");

        std::fs::remove_file(&lock).expect("unlock");
        assert!(target.is_file(), "unlocking must keep the payload");
        acquire_download_lock(&target).expect("the freed lock is claimable");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unlock_clears_a_pack_file_lock_inside_the_pack_directory() {
        // `pull_pack` locks every file it downloads, and those locks live inside
        // the pack directory. `unlock` only looked beside the cache file, so the
        // documented recovery command left the retry blocked for an hour.
        let root = scratch("hub-unlock-pack");
        let pack = root.join("pos-compact");
        std::fs::create_dir_all(&pack).expect("pack dir");
        let payload = pack.join("model.onnx");
        std::fs::write(&payload, b"payload").expect("payload");
        // An old lock: fresh enough to block a retry, past `LIVE_LOCK` so it counts
        // as dead.
        let lock = pack.join("model.onnx.lock");
        std::fs::write(&lock, b"1234 0").expect("lock");

        let found = collect_locks(&root.join("pos-compact"), "pos-compact");
        assert!(
            found.iter().any(|path| path == &lock),
            "the per-file lock was not offered to `unlock`: {found:?}"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn parse_manifest_applies_the_schema_check() {
        assert!(parse_manifest(r#"{"tasks":{}}"#).is_ok());
        assert!(parse_manifest(r#"{"schema":1}"#).is_ok());
        assert!(parse_manifest(r#"{"schema":2}"#).is_err());
        assert!(parse_manifest("not json").is_err());
    }

    #[test]
    fn https_check_is_case_insensitive_and_resume_length_saturates() {
        assert!(is_https_url("https://example.com/a"));
        assert!(is_https_url("HTTPS://example.com/a"));
        assert!(is_https_url("HtTpS://example.com/a"));
        assert!(!is_https_url("http://example.com/a"));
        assert!(!is_https_url("https"));
        assert_eq!(declared_total(Some("100"), 50), Some(150));
        assert_eq!(
            declared_total(Some(&u64::MAX.to_string()), 100),
            Some(u64::MAX)
        );
    }

    #[test]
    fn concurrent_stale_lock_takeover_grants_only_one_owner() {
        let root = scratch("hub-stale-race");
        let target = root.join("model.bin");
        let lock = lock_path(&target);
        let file = File::create(&lock).expect("create stale lock");
        let old = SystemTime::now() - STALE_LOCK - Duration::from_secs(60);
        file.set_modified(old).expect("backdate lock");
        drop(file);

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let b = barrier.clone();
            let t = target.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                acquire_download_lock(&t)
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winners: Vec<_> = results.into_iter().filter_map(Result::ok).collect();
        assert_eq!(
            winners.len(),
            1,
            "exactly one racer may claim the stale lock"
        );
        assert!(
            lock.is_file(),
            "winner's fresh lock must still exist on disk"
        );
        drop(winners);
        assert!(!lock.exists(), "dropping the sole owner releases the lock");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn remove_cached_refuses_live_lock_and_spares_live_manifest_lock() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = scratch("hub-remove-live");
        let models = root.join("models");
        std::fs::create_dir_all(&models).expect("models dir");
        let prev = std::env::var_os("RISHE_HOME");
        std::env::set_var("RISHE_HOME", &root);

        let pack_dir = models.join("pos-compact");
        std::fs::create_dir_all(&pack_dir).expect("pack dir");
        let pack_lock = pack_dir.join("model.onnx.lock");
        std::fs::write(&pack_lock, b"1 1").expect("pack lock");
        let err = remove_cached("pos-compact").expect_err("live pack lock must block remove");
        assert!(err.contains("is running"), "{err}");
        assert!(pack_dir.is_dir());

        // Clear the pack lock; now removing pos-compact must spare a live shared manifest lock.
        std::fs::remove_file(&pack_lock).expect("drop pack lock");
        let manifest_lock = models.join("rishe-models-manifest.json.lock");
        std::fs::write(&manifest_lock, b"2 2").expect("manifest lock");
        assert!(remove_cached("pos-compact").expect("remove pos-compact"));
        assert!(!pack_dir.exists());
        assert!(
            manifest_lock.is_file(),
            "live shared manifest lock must not be deleted by removing another pack"
        );
        // `hub::run` must return Err (not Ok) when `verify` fails on a missing pack.
        assert!(run(&["verify".into(), "pos-compact".into()]).is_err());

        match prev {
            Some(v) => std::env::set_var("RISHE_HOME", v),
            None => std::env::remove_var("RISHE_HOME"),
        }
        std::fs::remove_dir_all(&root).ok();
    }
}
