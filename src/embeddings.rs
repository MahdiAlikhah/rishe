use crate::normalize_ops::fold_arabic_letters;
use crate::tokenizer::Tokenizer;
use fst::{Map, MapBuilder};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};

/// Magic prefix of the compact binary embedding format.
const MAGIC: &[u8; 4] = b"RVEC";
/// Binary format version written by this crate.
const VERSION: u16 = 1;
const DTYPE_F32: u8 = 0;
const DTYPE_F16: u8 = 1;
/// `RVEC` magic, version, dtype tag, `u32` dim and `u32` vocab size.
const HEADER_LEN: usize = 15;

/// Ceiling on `vocab * dim` floats admitted from a `.vec` header. A real pack is
/// far below it (300 dims x ~70k words is ~21M); a corrupt or hostile header is
/// refused the same way on every platform instead of depending on the allocator.
const MAX_LOAD_ELEMENTS: usize = 1 << 31;

/// Storage width of an embedding file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// 4-byte floats.
    F32,
    /// 2-byte half floats, decoded to `f32` on load.
    F16,
}

impl DType {
    /// Format name: `f32` or `f16`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    /// Parse the name accepted on the command line.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" => Some(Self::F32),
            "f16" | "float16" | "half" => Some(Self::F16),
            _ => None,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::F32 => DTYPE_F32,
            Self::F16 => DTYPE_F16,
        }
    }

    /// Bytes per stored value.
    fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// Encode a `.rvec` header, vocabulary blob and vector payload into `writer`.
fn write_binary<W: Write>(
    writer: &mut W,
    dim: usize,
    words: &[Box<str>],
    vectors: &[f32],
    dtype: DType,
) -> Result<(), String> {
    let dim = u32::try_from(dim).map_err(|_| "embedding dimension is too large".to_string())?;
    let vocab = u32::try_from(words.len()).map_err(|_| "vocabulary is too large".to_string())?;
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.push(dtype.tag());
    header.extend_from_slice(&dim.to_le_bytes());
    header.extend_from_slice(&vocab.to_le_bytes());
    writer
        .write_all(&header)
        .map_err(|error| format!("write error: {error}"))?;

    for word in words {
        let length = u16::try_from(word.len()).map_err(|_| {
            format!(
                "word {word:?} is longer than {} bytes and cannot be stored",
                u16::MAX
            )
        })?;
        writer
            .write_all(&length.to_le_bytes())
            .and_then(|()| writer.write_all(word.as_bytes()))
            .map_err(|error| format!("write error: {error}"))?;
    }

    let width = dtype.width();
    let mut buffer = Vec::with_capacity((1 << 16) * width);
    for (index, value) in vectors.iter().enumerate() {
        match dtype {
            DType::F32 => buffer.extend_from_slice(&value.to_le_bytes()),
            DType::F16 => {
                // `f32_to_f16` rounds 65504..65520 down to the finite maximum and
                // saturates only past it, and `checked` refuses a non-finite
                // value on load, so test the rounded value rather than a bound.
                let stored = f32_to_f16(*value);
                if stored & 0x7FFF == 0x7C00 {
                    let word = words.get(index / dim as usize).map_or("?", |word| &**word);
                    return Err(format!(
                        "cannot store {value} for {word:?} as f16: it would be stored as \
                         infinity; use f32"
                    ));
                }
                buffer.extend_from_slice(&stored.to_le_bytes());
            }
        }
        if buffer.len() >= (1 << 20) {
            writer
                .write_all(&buffer)
                .map_err(|error| format!("write error: {error}"))?;
            buffer.clear();
        }
    }
    writer
        .write_all(&buffer)
        .map_err(|error| format!("write error: {error}"))
}

/// Reject a decoded value that would turn every similarity into NaN.
fn checked(value: f32) -> Result<f32, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err("embedding file contains a non-finite value".to_string())
    }
}

/// Per-row L2 norms, computed in `f64` so squaring a large component cannot
/// overflow to infinity.
///
/// With an `f32` accumulator a finite row like `[1e20, 0, 0]` squares to
/// infinity, the norm becomes infinity, and every cosine against it is
/// `NaN` — the exact value `checked` exists to prevent. An infinite norm is
/// still possible from a finite `f64` product (or from a row whose length
/// exceeds `f32::MAX` only after the sum), so it is reported rather than stored.
fn row_norms(vectors: &[f32], dim: usize) -> Result<Vec<f32>, String> {
    vectors
        .chunks_exact(dim)
        .map(|row| {
            let norm = row
                .iter()
                .map(|&value| f64::from(value) * f64::from(value))
                .sum::<f64>()
                .sqrt();
            if norm > f64::from(f32::MAX) {
                return Err(format!(
                    "embedding file has a row too large to compare: its length exceeds {}",
                    f32::MAX
                ));
            }
            Ok(norm as f32)
        })
        .collect()
}

/// Sorted, duplicate-free FST over the vocabulary, mapping a word to its row.
///
/// A file may list a word twice; the first row wins, so the order is
/// `(word, row)` rather than `word`. `sort_unstable_by` on the word alone left
/// the winner up to the sort implementation, which made the result depend on
/// the file size.
fn build_index(words: &[Box<str>]) -> Result<Map<Vec<u8>>, String> {
    let mut order: Vec<u32> = (0..words.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        words[a as usize]
            .cmp(&words[b as usize])
            .then_with(|| a.cmp(&b))
    });

    let mut builder = MapBuilder::new(Vec::<u8>::with_capacity(words.len() * 16))
        .map_err(|error| format!("fst error: {error}"))?;
    let mut previous: Option<&str> = None;
    for &index in &order {
        let word = &*words[index as usize];
        if previous == Some(word) {
            continue;
        }
        builder
            .insert(word.as_bytes(), index as u64)
            .map_err(|error| format!("fst error: {error}"))?;
        previous = Some(word);
    }
    Map::new(
        builder
            .into_inner()
            .map_err(|error| format!("fst error: {error}"))?,
    )
    .map_err(|error| format!("fst error: {error}"))
}

/// Convert an IEEE 754 binary16 bit pattern to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let decoded = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            // Subnormal half: renormalize into a normal f32.
            let mut mantissa = mantissa;
            let mut shift = 0_u32;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                shift += 1;
            }
            mantissa &= 0x03ff;
            let exponent = 127 - 15 - shift + 1;
            sign | (exponent << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        // Inf or NaN.
        sign | (0xff << 23) | (mantissa << 13)
    } else {
        sign | ((exponent + 127 - 15) << 23) | (mantissa << 13)
    };
    f32::from_bits(decoded)
}

/// Convert `f32` to an IEEE 754 binary16 bit pattern, rounding half to even and
/// saturating to infinity like a hardware conversion.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // Preserve infinity and collapse NaN payloads into a quiet NaN.
        let nan = if mantissa == 0 {
            0
        } else {
            0x200 | ((mantissa >> 13) as u16)
        };
        return sign | 0x7c00 | nan;
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        let shift = (14 - half_exponent) as u32;
        if shift > 24 {
            return sign;
        }
        let significand = mantissa | 0x80_0000;
        let half = significand >> shift;
        let remainder = significand & ((1 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let rounds_up = remainder > halfway || (remainder == halfway && half & 1 == 1);
        return sign | (half as u16 + u16::from(rounds_up));
    }
    let half = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    let rounds_up = remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1);
    sign | (half as u16 + u16::from(rounds_up))
}

/// Static word embeddings loaded from a fastText/word2vec `.vec` text file or a
/// compact binary `.rvec` file.
///
/// The vocabulary is an FST mapping word -> row index; vectors live in one flat
/// row-major `f32` buffer, so lookups are O(word length) and the model is shared
/// read-only across threads. Binary files are decoded to `f32` on load; storing
/// them in `f16` only shrinks the file on disk.
#[cfg_attr(feature = "python", pyo3::pyclass(frozen, module = "rishe._core"))]
pub struct Embeddings {
    /// Absolute path the vectors were loaded from; pickling stores this, not them.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) path: PathBuf,
    dim: usize,
    vectors: Vec<f32>,
    norms: Vec<f32>,
    words: Vec<Box<str>>,
    index: Map<Vec<u8>>,
    dtype: DType,
}

impl Embeddings {
    /// Load an embedding pack from a text `.vec` or binary `.rvec` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let mut file =
            File::open(path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
        let mut magic = [0_u8; 4];
        let read = file
            .read(&mut magic)
            .map_err(|error| format!("read error: {error}"))?;
        file.rewind()
            .map_err(|error| format!("read error: {error}"))?;
        let mut loaded = if read == 4 && &magic == MAGIC {
            Self::load_binary(file)
        } else {
            Self::load_text(file)
        }?;
        loaded.path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        Ok(loaded)
    }

    /// Write this model as a compact binary `.rvec` file in the given storage
    /// width. The vocabulary order and row order are preserved, so an `f16`
    /// file decodes to values very close to the original `f32` ones.
    pub fn save(&self, path: impl AsRef<Path>, dtype: DType) -> Result<(), String> {
        let path = path.as_ref();
        let mut temporary = path.as_os_str().to_os_string();
        // Per-call temp name: two saves into one path, even from threads, must
        // not create, truncate and interleave the same `.part` file.
        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        temporary.push(format!(".{}.{unique}.part", std::process::id()));
        let temporary = std::path::PathBuf::from(temporary);
        let file = File::create(&temporary)
            .map_err(|error| format!("cannot create {}: {error}", temporary.display()))?;
        let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
        let written = write_binary(&mut writer, self.dim, &self.words, &self.vectors, dtype)
            .and_then(|()| {
                writer
                    .flush()
                    .map_err(|error| format!("write error: {error}"))
            });
        // Flush pushes the bytes out of this process, not out of the page cache:
        // without the fsync a crash after the rename leaves the target short or
        // empty, which would destroy a file that was good before.
        let written = written.and_then(|()| {
            writer
                .into_inner()
                .map_err(|error| format!("write error: {error}"))?
                .sync_all()
                .map_err(|error| format!("write error: {error}"))
        });
        if let Err(error) = written {
            let _ = std::fs::remove_file(&temporary);
            return Err(error);
        }
        std::fs::rename(&temporary, path).map_err(|error| {
            // A failed rename must not leave the `.part` behind.
            let _ = std::fs::remove_file(&temporary);
            error.to_string()
        })
    }

    /// Storage width of the file this model was loaded from.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    fn load_text(file: File) -> Result<Self, String> {
        let file_len = file
            .metadata()
            .map_err(|error| format!("read error: {error}"))?
            .len();
        let reader = BufReader::with_capacity(1 << 20, file);
        let mut lines = reader.lines();

        let header = lines
            .next()
            .ok_or_else(|| "empty embedding file".to_string())?
            .map_err(|error| format!("read error: {error}"))?;
        let mut header_fields = header.split_ascii_whitespace();
        let declared = header_fields
            .next()
            .and_then(|value| value.parse::<usize>().ok());
        let dim = header_fields
            .next()
            .and_then(|value| value.parse::<usize>().ok());
        let (Some(declared), Some(dim)) = (declared, dim) else {
            return Err(
                "expected a '<vocab> <dim>' header on the first line of the .vec file".to_string(),
            );
        };
        if dim == 0 {
            return Err("embedding dimension must be positive".to_string());
        }

        // Both reservations are sized from an untrusted header, so the header
        // has to be refused before either is attempted. A cap alone is not
        // enough: `try_reserve` only fails on a strict allocator, and an
        // overcommitting one (macOS, Linux under overcommit) grants the request
        // and turns it into an OOM kill later. `2000000000 1` is under
        // MAX_LOAD_ELEMENTS yet still asks for 30 GB of pointers.
        //
        // A row costs at least one byte for its word and two per value
        // (separator plus digit), so the file length is a hard ceiling on the
        // row count. The bound is loose by construction, so a valid file can
        // never be rejected, and the message names the ceiling reached.
        let elements = declared.saturating_mul(dim);
        if elements > MAX_LOAD_ELEMENTS {
            return Err("embedding file is too large for available memory".to_string());
        }
        let min_row = 1_usize.saturating_add(dim.saturating_mul(2));
        let max_rows = (file_len / min_row as u64).min(usize::MAX as u64) as usize;
        if declared > max_rows {
            return Err(format!(
                "header declares {declared} vectors but the file has at most {max_rows}"
            ));
        }

        if declared == 0 {
            return Err("embedding file contains no vectors".to_string());
        }

        let mut words: Vec<Box<str>> = Vec::new();
        words
            .try_reserve(declared)
            .map_err(|_| "embedding file is too large for available memory".to_string())?;
        let mut vectors: Vec<f32> = Vec::new();
        vectors
            .try_reserve(elements)
            .map_err(|_| "embedding file is too large for available memory".to_string())?;

        for (line_number, line) in lines.enumerate() {
            let line = line.map_err(|error| format!("read error: {error}"))?;
            let mut fields = line.split_ascii_whitespace();
            let Some(word) = fields.next() else {
                continue;
            };
            if words.len() >= declared {
                return Err(format!(
                    "header declares {declared} vectors but the file has more"
                ));
            }
            let row_start = vectors.len();
            for field in fields {
                let value = field.parse::<f32>().map_err(|_| {
                    format!(
                        "line {}: expected a float, found {field:?}",
                        line_number + 2
                    )
                })?;
                if !value.is_finite() {
                    return Err(format!(
                        "line {}: non-finite value {field:?}",
                        line_number + 2
                    ));
                }
                vectors.push(value);
            }
            if vectors.len() - row_start != dim {
                return Err(format!(
                    "line {}: expected {dim} values for {word:?}, found {}",
                    line_number + 2,
                    vectors.len() - row_start
                ));
            }
            words.push(word.into());
        }

        if words.len() != declared {
            return Err(format!(
                "header declares {declared} vectors but the file has {}",
                words.len()
            ));
        }
        if words.is_empty() {
            return Err("embedding file contains no vectors".to_string());
        }

        let index = build_index(&words)?;
        let norms = row_norms(&vectors, dim)?;

        Ok(Self {
            path: PathBuf::new(),
            dim,
            vectors,
            norms,
            words,
            index,
            dtype: DType::F32,
        })
    }

    /// Read a compact binary `.rvec` file produced by [`Embeddings::save`].
    fn load_binary(file: File) -> Result<Self, String> {
        let file_len = file
            .metadata()
            .map_err(|error| format!("read error: {error}"))?
            .len();
        // Without this the vocabulary loop costs two syscalls per word.
        let mut file = BufReader::with_capacity(1 << 20, file);
        let mut header = [0_u8; HEADER_LEN];
        file.read_exact(&mut header)
            .map_err(|error| format!("read error: {error}"))?;
        if &header[..4] != MAGIC {
            return Err("not an .rvec file (missing RVEC magic)".to_string());
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != VERSION {
            return Err(format!(
                "unsupported .rvec version {version}, this build reads version {VERSION}"
            ));
        }
        let dtype = match header[6] {
            DTYPE_F32 => DType::F32,
            DTYPE_F16 => DType::F16,
            other => return Err(format!("unknown .rvec dtype tag {other}")),
        };
        let dim = u32::from_le_bytes([header[7], header[8], header[9], header[10]]) as usize;
        let vocab = u32::from_le_bytes([header[11], header[12], header[13], header[14]]) as usize;
        if dim == 0 {
            return Err("embedding dimension must be positive".to_string());
        }
        if vocab == 0 {
            return Err("embedding file contains no vectors".to_string());
        }
        let count = vocab
            .checked_mul(dim)
            .ok_or_else(|| "embedding file is too large for available memory".to_string())?;
        let width = dtype.width();

        // Same rule as `load_text`: the header is untrusted, so clamp both
        // reservations to the file length instead of believing it. The comment
        // above `MAX_LOAD_ELEMENTS` explains why `try_reserve` is not a size
        // check. A real file needs `HEADER_LEN + 2 * vocab + width * count`
        // bytes, so this clamps to a value the file can actually justify.
        if count > MAX_LOAD_ELEMENTS {
            return Err("embedding file is too large for available memory".to_string());
        }
        let min_len = (HEADER_LEN as u64)
            .saturating_add((vocab as u64).saturating_mul(2))
            .saturating_add((count as u64).saturating_mul(width as u64));
        if file_len < min_len {
            return Err(format!(
                "embedding file is {file_len} bytes but its header needs at least {min_len}"
            ));
        }
        let budget = file_len.min(usize::MAX as u64) as usize;

        let mut words: Vec<Box<str>> = Vec::new();
        words
            .try_reserve(vocab.min(budget))
            .map_err(|_| "embedding file is too large for available memory".to_string())?;
        let mut scratch = vec![0_u8; u16::MAX as usize + 1];
        let mut vocabulary_len = 0_u64;
        for _ in 0..vocab {
            let mut length = [0_u8; 2];
            file.read_exact(&mut length)
                .map_err(|error| format!("read error: {error}"))?;
            let length = u16::from_le_bytes(length) as usize;
            file.read_exact(&mut scratch[..length])
                .map_err(|error| format!("read error: {error}"))?;
            vocabulary_len += 2 + length as u64;
            let word = std::str::from_utf8(&scratch[..length]).map_err(|_| {
                "embedding file contains a word that is not valid UTF-8".to_string()
            })?;
            words.push(word.into());
        }

        // The header promises `vocab * dim` values. Without this cross-check a
        // shrunken count decodes only part of the payload and leaves the rest as
        // trailing bytes, so a corrupt file loads as a smaller model instead of
        // being refused.
        let expected_len = HEADER_LEN as u64 + vocabulary_len + (count as u64) * width as u64;
        if file_len != expected_len {
            return Err(format!(
                "embedding file is {file_len} bytes but its header describes {expected_len}"
            ));
        }

        let mut vectors: Vec<f32> = Vec::new();
        vectors
            .try_reserve(count.min(budget))
            .map_err(|_| "embedding file is too large for available memory".to_string())?;
        // Decode in chunks so the raw bytes never sit in memory next to the
        // fully decoded buffer.
        let mut bytes = vec![0_u8; (1 << 20) * width];
        let mut remaining = count;
        while remaining > 0 {
            let take = remaining.min(bytes.len() / width);
            let chunk = &mut bytes[..take * width];
            file.read_exact(chunk)
                .map_err(|error| format!("read error: {error}"))?;
            match dtype {
                DType::F32 => {
                    for raw in chunk.as_chunks::<4>().0 {
                        vectors.push(checked(f32::from_le_bytes(*raw))?);
                    }
                }
                DType::F16 => {
                    for raw in chunk.as_chunks::<2>().0 {
                        vectors.push(checked(f16_to_f32(u16::from_le_bytes(*raw)))?);
                    }
                }
            }
            remaining -= take;
        }

        let index = build_index(&words)?;
        let norms = row_norms(&vectors, dim)?;

        Ok(Self {
            path: PathBuf::new(),
            dim,
            vectors,
            norms,
            words,
            index,
            dtype,
        })
    }

    /// Vector dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of words in the vocabulary.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Always `false` for a successfully loaded model.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline]
    fn row(&self, index: u64) -> &[f32] {
        let start = index as usize * self.dim;
        &self.vectors[start..start + self.dim]
    }

    /// Row number of a word, trying its Persian spelling when the text used the
    /// Arabic `ي`/`ك`.
    fn lookup(&self, word: &str) -> Option<u64> {
        self.index
            .get(word)
            .or_else(|| match fold_arabic_letters(word) {
                Cow::Owned(folded) => self.index.get(folded),
                Cow::Borrowed(_) => None,
            })
    }

    /// Whether the word is in the vocabulary.
    pub fn contains(&self, word: &str) -> bool {
        self.lookup(word).is_some()
    }

    /// The word's row, or `None` when it is out of vocabulary.
    pub fn vector(&self, word: &str) -> Option<&[f32]> {
        self.lookup(word).map(|index| self.row(index))
    }

    /// Cosine similarity in `-1..=1`, or `None` when either word is unknown; zero
    /// vectors score `0`.
    pub fn similarity(&self, first: &str, second: &str) -> Option<f32> {
        let first_index = self.lookup(first)?;
        let second_index = self.lookup(second)?;
        let first_norm = self.norms[first_index as usize];
        let second_norm = self.norms[second_index as usize];
        if first_norm == 0.0 || second_norm == 0.0 {
            return Some(0.0);
        }
        // The same scorer `most_similar` uses, so the two surfaces agree on one
        // pair.
        Some(self.score(first_index, second_index))
    }

    /// Cosine similarity of two rows, both of which are known to exist.
    ///
    /// One f64 divide per pair; the sum is the only hot loop, so it runs in f32
    /// with eight accumulators to let the compiler vectorize. A row of 1e20
    /// squares to infinity in `f32`, so a non-finite result falls back to the
    /// f64 accumulation that cannot overflow.
    fn score(&self, first_index: u64, second_index: u64) -> f32 {
        let first_norm = self.norms[first_index as usize];
        let second_norm = self.norms[second_index as usize];
        let product = f64::from(first_norm) * f64::from(second_norm);
        let score =
            (f64::from(dot8(self.row(first_index), self.row(second_index))) / product) as f32;
        if score.is_finite() {
            return score;
        }
        cosine(
            first_norm,
            self.row(first_index),
            second_norm,
            self.row(second_index),
        )
    }

    /// Mean of the vectors of all in-vocabulary tokens. OOV tokens are skipped.
    pub fn sentence_vector(&self, text: &str) -> Vec<f32> {
        let mut sum = vec![0.0f64; self.dim];
        let mut count = 0usize;
        for token in Tokenizer::tokenize(text) {
            let Some(index) = self.lookup(token.text) else {
                continue;
            };
            for (slot, &value) in sum.iter_mut().zip(self.row(index)) {
                *slot += value as f64;
            }
            count += 1;
        }
        let divisor = if count > 1 { count as f64 } else { 1.0 };
        sum.into_iter()
            .map(|slot| (slot / divisor) as f32)
            .collect()
    }

    /// One mean vector per text, computed in parallel; input order is preserved.
    pub fn sentence_vectors(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts
            .par_iter()
            .map(|text| self.sentence_vector(text))
            .collect()
    }

    /// Similarity of two texts from their best-matching words, not their means.
    ///
    /// [`sentence_vector`](Self::sentence_vector) averages a text into one point,
    /// which discards which words line up. That loses word order and negation
    /// position: "این کتاب خوب است" and "این کتاب خوب نیست" average to almost the
    /// same vector despite meaning the opposite. This matches each word in `first`
    /// against its closest word in `second` (and vice versa), then averages the two
    /// directional scores. On FarsTail entailment it ranks entailment above
    /// contradiction 72.9% of the time, against 71.9% for mean-vector cosine.
    ///
    /// OOV words are skipped on both sides. Returns `0` when either side has no
    /// in-vocabulary words, so an unscoreable pair never reads as a match.
    pub fn alignment_similarity(&self, first: &str, second: &str) -> f32 {
        let first_ids: Vec<u64> = Tokenizer::tokenize(first)
            .into_iter()
            .filter_map(|token| self.lookup(token.text))
            .collect();
        let second_ids: Vec<u64> = Tokenizer::tokenize(second)
            .into_iter()
            .filter_map(|token| self.lookup(token.text))
            .collect();
        if first_ids.is_empty() || second_ids.is_empty() {
            return 0.0;
        }

        let mut forward_max = vec![f32::NEG_INFINITY; first_ids.len()];
        let mut backward_max = vec![f32::NEG_INFINITY; second_ids.len()];
        for (i, &a) in first_ids.iter().enumerate() {
            if self.norms[a as usize] == 0.0 {
                continue;
            }
            for (j, &b) in second_ids.iter().enumerate() {
                if self.norms[b as usize] == 0.0 {
                    continue;
                }
                let sim = self.score(a, b);
                if sim > forward_max[i] {
                    forward_max[i] = sim;
                }
                if sim > backward_max[j] {
                    backward_max[j] = sim;
                }
            }
        }
        let mean = |vals: &[f32]| -> f64 {
            vals.iter()
                .map(|&v| {
                    if v == f32::NEG_INFINITY {
                        0.0
                    } else {
                        f64::from(v)
                    }
                })
                .sum::<f64>()
                / vals.len() as f64
        };
        ((mean(&forward_max) + mean(&backward_max)) / 2.0) as f32
    }

    /// Cosine similarity of the two mean vectors, or `0` when either is all zeros.
    pub fn sentence_similarity(&self, first: &str, second: &str) -> f32 {
        let first = self.sentence_vector(first);
        let second = self.sentence_vector(second);
        let first_norm = vector_norm(&first);
        let second_norm = vector_norm(&second);
        if first_norm == 0.0 || second_norm == 0.0 {
            return 0.0;
        }
        cosine(first_norm, &first, second_norm, &second)
    }

    /// Up to `n` nearest words by descending cosine similarity, excluding the query itself.
    pub fn most_similar(&self, word: &str, n: usize) -> Vec<(String, f32)> {
        let n = n.min(self.words.len());
        if n == 0 {
            return Vec::new();
        }
        let Some(query_index) = self.lookup(word) else {
            return Vec::new();
        };
        let word = self.words[query_index as usize].as_ref();
        let query_norm = self.norms[query_index as usize];
        if query_norm == 0.0 {
            return Vec::new();
        }

        // ponytail: linear scan over the vocabulary; fine for interactive use,
        // move to an ANN index if this ever lands on a request hot path.
        let mut heap: BinaryHeap<std::cmp::Reverse<Candidate<'_>>> =
            BinaryHeap::with_capacity(n + 1);
        for (index, candidate) in self.words.iter().enumerate() {
            // A file may list a word twice; skip the query by text, not only by row.
            if index as u64 == query_index || self.norms[index] == 0.0 || candidate.as_ref() == word
            {
                continue;
            }
            let score = self.score(query_index, index as u64);
            let candidate = Candidate {
                score,
                word: candidate.as_ref(),
            };
            if heap.len() < n {
                heap.push(std::cmp::Reverse(candidate));
            } else if let Some(std::cmp::Reverse(smallest)) = heap.peek() {
                if score > smallest.score {
                    heap.pop();
                    heap.push(std::cmp::Reverse(candidate));
                }
            }
        }

        let mut out: Vec<(String, f32)> = heap
            .into_iter()
            .map(|std::cmp::Reverse(candidate)| (candidate.word.to_owned(), candidate.score))
            .collect();
        // Equal scores must come back in a fixed order, or two runs of the same
        // query disagree about a near-tie that differs only in rounding.
        out.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }
}

#[derive(PartialEq)]
struct Candidate<'a> {
    score: f32,
    word: &'a str,
}

impl Eq for Candidate<'_> {}

impl PartialOrd for Candidate<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
    }
}

#[inline]
/// L2 norm of one vector, accumulated in `f64` for the same reason as
/// [`row_norms`]: squaring `1e20` in `f32` overflows, and an infinite norm turns
/// every cosine into `NaN`.
fn vector_norm(vector: &[f32]) -> f32 {
    vector
        .iter()
        .map(|&value| f64::from(value) * f64::from(value))
        .sum::<f64>()
        .sqrt() as f32
}

/// Dot product in `f32` with eight independent accumulators, so the compiler can
/// vectorize the scan. Used for the top-k search, where one rounding step in the
/// seventh digit cannot change which words come back.
fn dot8(first: &[f32], second: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 8];
    let (left_chunks, left_rest) = first.as_chunks::<8>();
    let (right_chunks, right_rest) = second.as_chunks::<8>();
    for (left, right) in left_chunks.iter().zip(right_chunks) {
        for (slot, (a, b)) in sums.iter_mut().zip(left.iter().zip(right)) {
            *slot += a * b;
        }
    }
    let mut total: f32 = sums.iter().sum();
    for (a, b) in left_rest.iter().zip(right_rest) {
        total += a * b;
    }
    total
}

/// Cosine similarity from two precomputed norms, accumulating in `f64`.
///
/// The norms are finite (see [`row_norms`]), but multiplying two of them as
/// `f32` can still overflow for large rows, and the products inside `dot` can
/// overflow on their own. Widening keeps a finite row finite all the way to the
/// result instead of returning `NaN`.
fn cosine(first_norm: f32, first: &[f32], second_norm: f32, second: &[f32]) -> f32 {
    let product = first_norm as f64 * second_norm as f64;
    let mut sum = 0.0_f64;
    for (a, b) in first.iter().zip(second) {
        sum += f64::from(*a) * f64::from(*b);
    }
    (sum / product) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: &str = "6 3\n\
کتاب 1 0 0\n\
خانه 0 1 0\n\
مدرسه 0.6 0.8 0\n\
سلام 0 0 1\n\
دنیا 0 0 0.5\n\
مردم 1 1 0\n";

    /// Scratch file inside `target/`, which is writable in every test runner.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("rishe-test-tmp");
        std::fs::create_dir_all(&dir).expect("create test scratch dir");
        dir.join(name)
    }

    #[test]
    fn a_huge_sentence_vector_is_not_nan() {
        // Summing the sentence ratio in `f32` overflows `1e20` squared to
        // infinity and gives `NaN` while `similarity` says 1.0.
        let path = scratch("embeddings_sentence_huge.vec");
        std::fs::write(&path, "2 3\nبزرگ 1e20 0 0\nکوچک 0 1 0\n").unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let same = embeddings.sentence_similarity("بزرگ", "بزرگ");
        assert!(same.is_finite(), "got {same}");
        assert!(same > 0.999_9, "got {same}");
        assert_eq!(embeddings.sentence_similarity("بزرگ", "کوچک"), 0.0);
    }

    #[test]
    fn test_load_lookup_and_math() {
        let path = scratch("embeddings_load.vec");
        std::fs::write(&path, TINY).unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(embeddings.len(), 6);
        assert_eq!(embeddings.dim(), 3);
        assert_eq!(embeddings.vector("کتاب"), Some([1.0, 0.0, 0.0].as_slice()));
        assert!(embeddings.vector("ناموجود").is_none());
        assert!(embeddings.contains("خانه"));
        assert!(!embeddings.contains("ناموجود"));

        let orthogonal = embeddings.similarity("کتاب", "خانه").unwrap();
        assert!(orthogonal.abs() < 1e-6);
        let diagonal = embeddings.similarity("کتاب", "مردم").unwrap();
        assert!((diagonal - 0.707_106_77).abs() < 1e-5);

        assert_eq!(embeddings.sentence_vector("کتاب خانه"), [0.5, 0.5, 0.0]);
        assert_eq!(embeddings.sentence_vector("کتاب ناموجود"), [1.0, 0.0, 0.0]);
        assert_eq!(embeddings.sentence_vector("ناموجود"), [0.0, 0.0, 0.0]);
        assert!(embeddings.sentence_similarity("کتاب", "کتاب") > 0.999_9);
        assert_eq!(embeddings.sentence_similarity("کتاب", "سلام"), 0.0);

        // Alignment matches word to word, so a shared word dominates even when
        // the mean vectors are diluted by extra words.
        assert!(embeddings.alignment_similarity("کتاب", "کتاب") > 0.999_9);
        // "کتاب خانه" vs "کتاب": the shared word scores 1.0 and the extra word
        // matches nothing, so forward averages 0.5, backward 1.0, result 0.75.
        // The mean vectors give 0.707_106_77 for the same pair, so alignment is
        // strictly the higher score and that is the point of the API.
        let aligned = embeddings.alignment_similarity("کتاب خانه", "کتاب");
        assert!((aligned - 0.75).abs() < 1e-5, "got {aligned}");
        assert!(aligned > embeddings.sentence_similarity("کتاب خانه", "کتاب"));
        // No shared vocabulary: nothing aligns, so it must not read as a match.
        assert_eq!(embeddings.alignment_similarity("کتاب", "سلام"), 0.0);
        assert_eq!(embeddings.alignment_similarity("ناموجود", "کتاب"), 0.0);
        assert_eq!(embeddings.alignment_similarity("کتاب", "ناموجود"), 0.0);

        let nearest = embeddings.most_similar("کتاب", 2);
        assert_eq!(nearest.len(), 2);
        assert_eq!(nearest[0].0, "مردم");
        assert!((nearest[0].1 - 0.707_106_77).abs() < 1e-5);
        assert_eq!(nearest[1].0, "مدرسه");
        assert!(embeddings.most_similar("ناموجود", 2).is_empty());

        let batch = embeddings.sentence_vectors(&["کتاب".into(), "خانه".into()]);
        assert_eq!(batch, vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]]);
    }

    #[test]
    fn test_rejects_malformed_files() {
        let path = scratch("embeddings_bad.vec");
        std::fs::write(&path, "not a header\n").unwrap();
        assert!(Embeddings::load(&path).is_err());

        std::fs::write(&path, "1 3\nکتاب 1 0\n").unwrap();
        assert!(Embeddings::load(&path).is_err());

        std::fs::write(&path, "1000 3\nکتاب 1 0 0\nخانه 0 1 0\n").unwrap();
        let error = Embeddings::load(&path)
            .err()
            .expect("a header count mismatch must be an error");
        assert!(error.contains("declares 1000"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_rejects_headers_bigger_than_the_file() {
        // Both reservations are sized from an untrusted header. `1900000000 1`
        // is under MAX_LOAD_ELEMENTS but still asks for 30 GB of pointers and
        // an overcommitting allocator grants it before the read ever fails.
        let path = scratch("embeddings_huge_vocab.vec");
        for header in ["1900000000 1\n", "2000000000 1\n", "2000000000 300\n"] {
            std::fs::write(&path, header).unwrap();
            let error = Embeddings::load(&path)
                .err()
                .unwrap_or_else(|| panic!("{header:?} must be rejected"));
            assert!(
                error.contains("the file has at most")
                    || error.contains("too large for available memory"),
                "{header:?}: {error}"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_rejects_binary_headers_bigger_than_the_file() {
        let path = scratch("embeddings_huge_vocab.rvec");
        let write_header = |dim: u32, vocab: u32| {
            let mut header = Vec::new();
            header.extend_from_slice(MAGIC);
            header.extend_from_slice(&VERSION.to_le_bytes());
            header.push(DTYPE_F32);
            header.extend_from_slice(&dim.to_le_bytes());
            header.extend_from_slice(&vocab.to_le_bytes());
            std::fs::write(&path, &header).unwrap();
        };

        // `u32::MAX` words is `6e11` floats: past MAX_LOAD_ELEMENTS, so it must
        // be refused by the cap rather than by the allocator. Without the cap
        // the reservation succeeds on an overcommitting allocator and the error
        // only surfaces later as a failed read.
        write_header(300, u32::MAX);
        let error = Embeddings::load(&path)
            .err()
            .expect("a u32::MAX vocab must be an error");
        assert!(
            error.contains("too large for available memory"),
            "expected the cap to reject it, got: {error}"
        );

        // These stay under the cap but cannot fit the 15-byte file, so the load
        // must still fail rather than read them as if they were present.
        for (dim, vocab) in [(300_u32, 200_000_000), (1, 2_000_000)] {
            write_header(dim, vocab);
            assert!(
                Embeddings::load(&path).is_err(),
                "dim {dim} vocab {vocab} must be rejected"
            );
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_rejects_non_finite_values() {
        let path = scratch("embeddings_nonfinite.vec");
        std::fs::write(&path, "2 2\nکتاب 1 0\nبد nan 0\n").unwrap();
        let error = Embeddings::load(&path)
            .err()
            .expect("a non-finite value must be an error");
        assert!(error.contains("non-finite"), "{error}");

        let binary = scratch("embeddings_nonfinite.rvec");
        let words: Vec<Box<str>> = vec!["کتاب".into(), "بد".into()];
        write_binary(
            &mut std::fs::File::create(&binary).unwrap(),
            2,
            &words,
            &[1.0, 0.0, f32::NAN, 0.0],
            DType::F32,
        )
        .unwrap();
        assert!(Embeddings::load(&binary).is_err());
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&binary).ok();
    }

    #[test]
    fn test_huge_declared_vocabulary_is_an_error() {
        let path = scratch("embeddings_huge.vec");
        std::fs::write(&path, "1000000000000 1\n").unwrap();
        let error = Embeddings::load(&path)
            .err()
            .expect("huge header must be an error");
        assert!(error.contains("too large"), "{error}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_most_similar_clamps_an_oversized_count() {
        let path = scratch("embeddings_clamp.vec");
        std::fs::write(&path, TINY).unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(embeddings.most_similar("کتاب", usize::MAX).len(), 5);
    }

    #[test]
    fn test_most_similar_skips_a_duplicate_query_row() {
        let path = scratch("embeddings_duplicate.vec");
        std::fs::write(
            &path,
            "5 3\nکتاب 1 0 0\nخانه 0.9 0.1 0\nمدرسه 0.8 0.2 0\nکتاب 0 1 0\nاست 0.5 0.5 0\n",
        )
        .unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let nearest = embeddings.most_similar("کتاب", 10);
        assert!(
            nearest.iter().all(|(word, _)| word != "کتاب"),
            "{nearest:?}"
        );
        assert_eq!(nearest.len(), 3);
    }

    #[test]
    fn a_duplicate_vocabulary_row_always_resolves_to_the_first_one() {
        // The index sorted by word alone and `sort_unstable_by` may order equal
        // keys either way, so the winning row depended on the file size.
        let path = scratch("embeddings_duplicate_first.vec");
        std::fs::write(&path, "4 2\nکتاب 1 0\nخانه 0 1\nکتاب 0.5 0.5\nآب 1 1\n").unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(embeddings.vector("کتاب"), Some(&[1.0_f32, 0.0][..]));
    }

    #[test]
    fn similarity_agrees_with_most_similar_on_the_same_pair() {
        // Guards against `most_similar` and `similarity` using different scorers
        // (f32 dot product vs f64 loop), which gives one pair two answers.
        let path = scratch("embeddings_one_score.vec");
        std::fs::write(&path, TINY).unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        for (word, score) in embeddings.most_similar("کتاب", 10) {
            let direct = embeddings.similarity("کتاب", &word).expect("known pair");
            assert!((score - direct).abs() < 1e-6, "{word}: {score} vs {direct}");
        }
    }

    #[test]
    fn a_shrunken_vocab_count_in_the_header_is_refused() {
        // The reader decoded `count` values and ignored the rest, so a header
        // claiming fewer words loaded the leading bytes as a smaller model.
        let source = scratch("embeddings_header.vec");
        let binary = scratch("embeddings_header.rvec");
        std::fs::remove_file(&source).ok();
        std::fs::remove_file(&binary).ok();
        std::fs::write(&source, "2 3\nکتاب 1 0 0\nخانه 0 1 0\n").unwrap();
        let embeddings = Embeddings::load(&source).unwrap();
        embeddings.save(&binary, DType::F32).unwrap();
        std::fs::remove_file(&source).ok();

        let mut bytes = std::fs::read(&binary).unwrap();
        // The vocab count is the last four header bytes; claim one word instead
        // of two and leave the payload untouched.
        bytes[11..15].copy_from_slice(&1_u32.to_le_bytes());
        std::fs::write(&binary, &bytes).unwrap();
        let error = match Embeddings::load(&binary) {
            Ok(_) => panic!("a short count must be refused"),
            Err(error) => error,
        };
        std::fs::remove_file(&binary).ok();
        assert!(
            error.contains("but its header describes"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn an_f16_save_refuses_a_value_it_cannot_hold() {
        // A text file may hold any finite value; storing one above f16's range
        // would saturate to infinity and write a file `load` then rejects.
        let path = scratch("embeddings_f16_range.vec");
        let binary = scratch("embeddings_f16_range.rvec");
        // Start from a clean slate: an earlier run that panicked mid-test, or a
        // build that wrote the file anyway, must not decide this assertion.
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&binary).ok();
        std::fs::remove_file(scratch("embeddings_f16_range.rvec.part")).ok();

        std::fs::write(&path, "1 3\nw 70000 0 0\n").unwrap();
        let embeddings = Embeddings::load(&path).expect("70000 is a finite f32");

        let error = embeddings
            .save(&binary, DType::F16)
            .expect_err("f16 cannot hold 70000");
        assert!(error.contains("infinity"), "{error}");
        assert!(error.contains("use f32"), "{error}");
        assert!(
            !binary.exists() && !scratch("embeddings_f16_range.rvec.part").exists(),
            "a refused save must not leave a file behind"
        );

        // The boundary is 65520 (where the rounded value becomes infinity), not
        // 65504: 65508 rounds down to the finite maximum and must be accepted.
        std::fs::write(&path, "1 2\nw 65508 0\n").unwrap();
        let rounded = Embeddings::load(&path).expect("finite f32");
        rounded
            .save(&binary, DType::F16)
            .expect("65508 rounds to 65504");
        assert_eq!(
            Embeddings::load(&binary).unwrap().vector("w"),
            Some([65504.0, 0.0].as_slice())
        );

        // The same model still saves as f32, and that file loads back.
        embeddings.save(&binary, DType::F32).expect("f32 holds it");
        let reloaded = Embeddings::load(&binary).unwrap();
        assert_eq!(reloaded.vector("w"), Some([70000.0, 0.0, 0.0].as_slice()));
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&binary).ok();
    }

    #[test]
    fn a_huge_but_finite_row_still_gets_a_real_similarity() {
        // 1e20 squares to infinity in f32; the norms are accumulated in f64 so
        // the cosine stays finite instead of becoming NaN.
        let path = scratch("embeddings_big_row.vec");
        std::fs::write(&path, "2 3\nw 1e20 0 0\nx 1e20 0 0\n").unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let same = embeddings.similarity("w", "w").expect("known words");
        assert!(same.is_finite(), "similarity must not be NaN: {same}");
        assert!((same - 1.0).abs() < 1e-6, "{same}");
        let identical = embeddings.similarity("w", "x").expect("known words");
        assert!((identical - 1.0).abs() < 1e-6, "{identical}");

        // `most_similar` must produce finite scores too, not NaN ties.
        for (_, score) in embeddings.most_similar("w", 1) {
            assert!(score.is_finite(), "most_similar produced {score}");
        }
    }

    #[test]
    fn dot8_matches_the_plain_sum() {
        // 37 = 4 chunks of 8 plus a 5-element remainder, so both loops run.
        let first: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let second: Vec<f32> = (0..37).map(|i| (i as f32 * 0.21).cos()).collect();
        let expected: f64 = first
            .iter()
            .zip(&second)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let actual = f64::from(dot8(&first, &second));
        assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
    }

    #[test]
    fn most_similar_keeps_every_candidate_when_scores_tie() {
        // TINY gives distinct scores; these rows all match `x` equally, which
        // exercises the heap's `partial_cmp` tie path.
        let path = scratch("embeddings_ties.vec");
        std::fs::write(&path, "4 2\nx 1 0\na 0 1\nb 0 1\nc 0 1\n").unwrap();
        let embeddings = Embeddings::load(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let nearest = embeddings.most_similar("x", 3);
        assert_eq!(nearest.len(), 3, "{nearest:?}");
        let mut words: Vec<&str> = nearest.iter().map(|(word, _)| word.as_str()).collect();
        words.sort_unstable();
        assert_eq!(words, ["a", "b", "c"]);
        for (_, score) in &nearest {
            assert!(score.is_finite(), "{score}");
        }
    }

    #[test]
    fn concurrent_saves_never_leave_a_broken_file() {
        // Without a unique `.part` name per save, one save truncates and
        // interleaves the other's bytes before the rename publishes them.
        let text = scratch("embeddings_concurrent.vec");
        std::fs::write(&text, TINY).unwrap();
        let target = scratch("embeddings_concurrent.rvec");
        let (first, second) = (target.clone(), target.clone());
        let (one, two) = (text.clone(), text.clone());
        let a =
            std::thread::spawn(move || Embeddings::load(&one).unwrap().save(&first, DType::F32));
        let b =
            std::thread::spawn(move || Embeddings::load(&two).unwrap().save(&second, DType::F32));
        assert!(a.join().unwrap().is_ok(), "first save failed");
        assert!(b.join().unwrap().is_ok(), "second save failed");
        let loaded = Embeddings::load(&target).expect("the surviving file must load");
        assert_eq!(loaded.dim(), 3);
        assert_eq!(loaded.len(), 6);
    }

    #[test]
    fn test_binary_round_trip() {
        let text = scratch("embeddings_round.vec");
        std::fs::write(&text, TINY).unwrap();
        let embeddings = Embeddings::load(&text).unwrap();
        assert_eq!(embeddings.dtype(), DType::F32);

        let binary = scratch("embeddings_round.rvec");
        embeddings.save(&binary, DType::F32).unwrap();
        let reloaded = Embeddings::load(&binary).unwrap();
        assert_eq!(reloaded.dtype(), DType::F32);
        assert_eq!(reloaded.dim(), embeddings.dim());
        assert_eq!(reloaded.len(), embeddings.len());
        for word in ["کتاب", "خانه", "مدرسه", "سلام", "دنیا", "مردم"] {
            assert_eq!(reloaded.vector(word), embeddings.vector(word));
        }
        assert_eq!(
            reloaded.most_similar("کتاب", 8).len(),
            embeddings.most_similar("کتاب", 8).len()
        );

        let half_path = scratch("embeddings_round_half.rvec");
        embeddings.save(&half_path, DType::F16).unwrap();
        let half_bytes = std::fs::metadata(&half_path).unwrap().len();
        let full_bytes = std::fs::metadata(&binary).unwrap().len();
        assert!(
            half_bytes < full_bytes,
            "f16 file {half_bytes} vs f32 {full_bytes}"
        );

        let half = Embeddings::load(&half_path).unwrap();
        assert_eq!(half.dtype(), DType::F16);
        assert_eq!(half.len(), embeddings.len());
        for word in ["کتاب", "خانه", "مدرسه", "سلام", "دنیا", "مردم"] {
            let original = embeddings.vector(word).unwrap();
            let decoded = half.vector(word).unwrap();
            assert_eq!(decoded.len(), original.len());
            for (left, right) in original.iter().zip(decoded) {
                assert!(
                    (left - right).abs() <= 1e-3 * left.abs().max(1.0),
                    "{word}: {left} vs {right}"
                );
            }
        }
        let original = embeddings.similarity("کتاب", "خانه").unwrap();
        let decoded = half.similarity("کتاب", "خانه").unwrap();
        assert!((original - decoded).abs() < 1e-3);
        std::fs::remove_file(&text).ok();
        std::fs::remove_file(&binary).ok();
        std::fs::remove_file(&half_path).ok();
    }

    /// DO NOT EDIT this fixture: it pins `.rvec` version 1; the writer may
    /// evolve, this reader must always load it.
    const RVEC_V1_FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/rvec-v1-f16.rvec"
    );

    #[test]
    fn rvec_v1_fixture_loads_forever() {
        let embeddings = Embeddings::load(RVEC_V1_FIXTURE).expect("load pinned .rvec v1 fixture");

        assert_eq!(embeddings.dim(), 3);
        assert_eq!(embeddings.len(), 5);
        assert_eq!(embeddings.dtype(), DType::F16);

        // Vocabulary order is the order stored in the file, so this pins the
        // u16-length-prefixed UTF-8 word encoding.
        let expected_words = ["کتاب", "خانه", "مدرسه", "سلام", "دنیا"];
        let words: Vec<&str> = embeddings.words.iter().map(|word| &**word).collect();
        assert_eq!(words, expected_words.to_vec());

        // Rows are pinned to the f16 encoding of the original f32 values.
        let expected_rows: [[f32; 3]; 5] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 0.8, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.5],
        ];
        for (word, expected) in expected_words.iter().zip(expected_rows) {
            let row = embeddings.vector(word).expect("fixture word is present");
            assert_eq!(row.len(), 3);
            for (actual, expected) in row.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                    "{word}: expected {expected}, decoded {actual}"
                );
            }
        }
        assert!(embeddings.contains("مدرسه"));
        assert!(embeddings.vector("ناموجود").is_none());
    }

    #[test]
    fn rvec_v1_fixture_corruption_is_rejected() {
        let fixture = std::fs::read(RVEC_V1_FIXTURE).expect("read pinned .rvec v1 fixture");
        assert_eq!(&fixture[..4], MAGIC);
        let path = scratch("rvec_v1_corrupt.rvec");
        let load_bytes = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Embeddings::load(&path)
        };

        // Truncated header, vocabulary and payload must return Err, never panic.
        assert!(load_bytes(&fixture[..10]).is_err());
        assert!(load_bytes(&fixture[..20]).is_err());
        assert!(load_bytes(&fixture[..fixture.len() - 1]).is_err());

        let mut wrong_version = fixture.clone();
        wrong_version[4] = 2;
        assert!(load_bytes(&wrong_version).is_err());

        let mut wrong_magic = fixture.clone();
        wrong_magic[0] = b'X';
        assert!(load_bytes(&wrong_magic).is_err());

        // A header that claims a huge vocabulary must be refused, not abort the
        // process while reserving memory for the word list.
        let mut huge_vocab = Vec::new();
        huge_vocab.extend_from_slice(MAGIC);
        huge_vocab.extend_from_slice(&1_u16.to_le_bytes());
        huge_vocab.push(DTYPE_F16);
        huge_vocab.extend_from_slice(&1_u32.to_le_bytes());
        huge_vocab.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(load_bytes(&huge_vocab).is_err());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_rejects_malformed_binaries() {
        fn header(version: u16, dtype: u8, dim: u32, vocab: u32) -> Vec<u8> {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(MAGIC);
            bytes.extend_from_slice(&version.to_le_bytes());
            bytes.push(dtype);
            bytes.extend_from_slice(&dim.to_le_bytes());
            bytes.extend_from_slice(&vocab.to_le_bytes());
            bytes
        }

        let path = scratch("embeddings_bad.rvec");
        let rejected = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Embeddings::load(&path).is_err()
        };

        assert!(rejected(b"RVEC\x02\x00\x00"));
        assert!(rejected(&header(VERSION + 1, DTYPE_F16, 4, 2)));
        assert!(rejected(&header(VERSION, 7, 4, 2)));
        assert!(rejected(&header(VERSION, DTYPE_F16, 0, 2)));
        assert!(rejected(&header(VERSION, DTYPE_F16, 4, 0)));
        // A well-formed header with a truncated payload must fail cleanly.
        assert!(rejected(&header(VERSION, DTYPE_F16, 4, 2)));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn test_half_precision_conversion() {
        assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
        assert_eq!(f16_to_f32(f32_to_f16(-0.0)).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(-2.0)), -2.0);
        assert_eq!(f16_to_f32(f32_to_f16(65_504.0)), 65_504.0);
        assert!(f16_to_f32(f32_to_f16(1.0e9)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        for value in [0.1_f32, 0.6, -0.8, std::f32::consts::PI, 1.0e-5, 1.0e-8] {
            let round_trip = f16_to_f32(f32_to_f16(value));
            assert!(
                (value - round_trip).abs() <= 1e-3 * value.abs() + 6.0e-8,
                "{value} -> {round_trip}"
            );
        }
        // Subnormals must survive the trip instead of flushing to zero.
        let tiny = f16_to_f32(0x0001);
        assert!(tiny > 0.0 && tiny < 1.0e-6);
        assert_eq!(f32_to_f16(tiny), 0x0001);
    }

    #[test]
    fn embedding_loaded_pack() {
        // `pull_test_packs.py` exports this and `pack-tests` asserts it is set.
        // A set-but-missing path is an error: a silent `return` made a mistyped
        // variable name look like a passing test.
        let Some(path) = std::env::var("RISHE_EMBEDDINGS_PACK").ok() else {
            return;
        };
        assert!(
            std::path::Path::new(&path).exists(),
            "RISHE_EMBEDDINGS_PACK is set to {path:?}, which does not exist"
        );
        let embeddings = Embeddings::load(&path).expect("load embedding pack");
        assert_eq!(embeddings.dim(), 300);
        assert!(embeddings.len() >= 30_000);
        assert!(embeddings.contains("کتاب"));
        assert_eq!(embeddings.most_similar("کتاب", 5).len(), 5);
        assert!((embeddings.similarity("کتاب", "کتاب").unwrap() - 1.0).abs() < 1e-5);
        let vector = embeddings.sentence_vector("این کتاب خوب است");
        assert_eq!(vector.len(), 300);
        assert!(vector.iter().any(|value| *value != 0.0));
    }

    #[test]
    fn rejects_excess_text_rows_and_undersized_rvec_before_allocating() {
        let dir = std::env::temp_dir().join(format!("rishe-embed-bounds-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let vec_path = dir.join("excess.vec");
        std::fs::write(&vec_path, "1 2\na 1 0\nb 0 1\n").unwrap();
        let err = Embeddings::load(&vec_path)
            .err()
            .expect("extra rows must fail");
        assert!(err.contains("has more"), "{err}");

        // Header claims 1_000_000 1-d f32 vectors (needs >= 6 MB), file is only 15 bytes.
        let rvec_path = dir.join("tiny.rvec");
        let mut header = Vec::from(&b"RVEC"[..]);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.push(DTYPE_F32);
        header.extend_from_slice(&1_u32.to_le_bytes());
        header.extend_from_slice(&1_000_000_u32.to_le_bytes());
        std::fs::write(&rvec_path, &header).unwrap();
        let err = Embeddings::load(&rvec_path)
            .err()
            .expect("undersized rvec must fail");
        assert!(err.contains("needs at least"), "{err}");

        // Valid large rows must not overflow f32 sums to Inf/NaN in sentence_vector.
        let big_path = dir.join("big.vec");
        std::fs::write(&big_path, "2 3\nw 2e38 0 0\nneg -2e38 0 0\n").unwrap();
        let big = Embeddings::load(&big_path).expect("load big.vec");
        let mean_same = big.sentence_vector("w w");
        assert!(mean_same.iter().all(|v| v.is_finite()), "{mean_same:?}");
        let mean_cancel = big.sentence_vector("w w neg neg");
        assert_eq!(mean_cancel, [0.0, 0.0, 0.0]);
        let sim = big.sentence_similarity("w w", "w w");
        assert!(sim.is_finite() && (sim - 1.0).abs() < 1e-5, "{sim}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
