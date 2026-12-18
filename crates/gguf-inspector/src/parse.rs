use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAX_STR_LEN: u64 = 16 * 1024 * 1024;
const MAX_KEPT_ARRAY_ELEMS: u64 = 4096;
const MAX_ARRAY_DEPTH: u32 = 8;
const MAX_TENSOR_DIMS: u32 = 8;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_METADATA_KV: u64 = 1_000_000;
const MAX_ALIGNMENT: u64 = 1 << 20;
const MAX_BLOCK_COUNT: u32 = 65_536;
/// Minimum serialized size of a tensor table entry: name len (8) + n_dims (4) + type (4) + offset (8).
const MIN_TENSOR_ENTRY_BYTES: u64 = 24;
const MAX_PREALLOC_TENSORS: usize = 4096;
const MAX_PREALLOC_ARRAY_ELEMS: usize = 256;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    SkippedArray { count: u64 },
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u32_list(&self) -> Option<Vec<u32>> {
        match self {
            Self::Array(items) => items.iter().map(Self::as_u32).collect(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to the aligned start of the tensor data section.
    pub offset: u64,
    /// Estimated on-disk size: distance to the next tensor offset (or end of file),
    /// including alignment padding. Works for unknown quantization types.
    pub est_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufSummary {
    pub version: u32,
    pub alignment: u64,
    pub file_size: u64,
    pub tensor_data_start: u64,
    pub architecture: String,
    pub block_count: u32,
    pub head_count: u32,
    /// Uniform value; for mixed per-layer arrays this is the maximum value.
    pub head_count_kv: u32,
    /// Present when the GGUF stores `attention.head_count_kv` as a per-layer array.
    pub head_count_kv_per_layer: Option<Vec<u32>>,
    pub key_dim: u32,
    pub value_dim: u32,
    pub sliding_window: Option<u32>,
    pub split_no: Option<u32>,
    pub split_count: Option<u32>,
    pub chat_template: Option<String>,
    pub tensors: Vec<TensorInfo>,
    pub metadata: HashMap<String, MetaValue>,
}

struct Reader {
    inner: BufReader<File>,
    file_size: u64,
}

impl Reader {
    fn new(file: File, file_size: u64) -> Self {
        Self {
            inner: BufReader::new(file),
            file_size,
        }
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.inner
            .read_exact(buf)
            .context("unexpected end of GGUF file")
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn remaining_bytes(&mut self) -> Result<u64> {
        let pos = self.inner.stream_position()?;
        Ok(self.file_size.saturating_sub(pos))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_STR_LEN {
            bail!("GGUF string length {len} exceeds cap of {MAX_STR_LEN} bytes");
        }
        let remaining = self.remaining_bytes()?;
        if len > remaining {
            bail!("truncated GGUF: string length {len} exceeds remaining {remaining} bytes");
        }
        let len = usize::try_from(len).context("GGUF string length does not fit in memory")?;
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).context("invalid UTF-8 in GGUF string")
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        // Avoid stream_position() + seek() syscalls when skipping small scalars.
        if bytes <= 8 {
            let mut scratch = [0u8; 8];
            return self.read_exact(&mut scratch[..bytes as usize]);
        }
        let pos = self.inner.stream_position()?;
        let end = pos
            .checked_add(bytes)
            .context("GGUF offset overflow while skipping data")?;
        if end > self.file_size {
            bail!(
                "truncated GGUF: skipping {bytes} bytes at offset {pos} exceeds file size {}",
                self.file_size
            );
        }
        self.inner.seek(SeekFrom::Start(end))?;
        Ok(())
    }
}

fn fixed_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        // UINT8, INT8, BOOL
        0 | 1 | 7 => Some(1),
        // UINT16, INT16
        2 | 3 => Some(2),
        // UINT32, INT32, FLOAT32
        4..=6 => Some(4),
        // UINT64, INT64, FLOAT64
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_array_elements(rd: &mut Reader, elem_type: u32, count: u64, depth: u32) -> Result<()> {
    if let Some(size) = fixed_scalar_size(elem_type) {
        let bytes = count
            .checked_mul(size)
            .context("GGUF array byte size overflow")?;
        return rd.skip(bytes);
    }
    for _ in 0..count {
        skip_value(rd, elem_type, depth)?;
    }
    Ok(())
}

/// Skip a metadata value without allocating it. Arrays of fixed-size scalars are skipped
/// with a seek; arrays of strings/arrays walk the length prefixes.
fn skip_value(rd: &mut Reader, vtype: u32, depth: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => rd.skip(1),
        2 | 3 => rd.skip(2),
        4..=6 => rd.skip(4),
        10..=12 => rd.skip(8),
        8 => {
            let len = rd.read_u64()?;
            if len > MAX_STR_LEN {
                bail!("GGUF string length {len} exceeds cap of {MAX_STR_LEN} bytes");
            }
            rd.skip(len)
        }
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                bail!("GGUF metadata arrays are nested too deeply");
            }
            let elem_type = rd.read_u32()?;
            let count = rd.read_u64()?;
            skip_array_elements(rd, elem_type, count, depth + 1)
        }
        other => bail!("unknown GGUF metadata type: {other}"),
    }
}

/// Read a metadata value that we intend to keep. Huge arrays are skipped and represented
/// only by their element count so tokenizer tables never land in memory.
fn read_value(rd: &mut Reader, vtype: u32, depth: u32) -> Result<MetaValue> {
    Ok(match vtype {
        0 => MetaValue::U64(rd.read_u8()? as u64),
        1 => MetaValue::I64(rd.read_u8()? as i8 as i64),
        2 => MetaValue::U64(rd.read_u16()? as u64),
        3 => MetaValue::I64(rd.read_u16()? as i16 as i64),
        4 => MetaValue::U64(rd.read_u32()? as u64),
        5 => MetaValue::I64(rd.read_u32()? as i32 as i64),
        6 => MetaValue::F64(f32::from_bits(rd.read_u32()?) as f64),
        7 => MetaValue::Bool(rd.read_u8()? != 0),
        8 => MetaValue::Str(rd.read_string()?),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                bail!("GGUF metadata arrays are nested too deeply");
            }
            let elem_type = rd.read_u32()?;
            let count = rd.read_u64()?;
            if count > MAX_KEPT_ARRAY_ELEMS {
                skip_array_elements(rd, elem_type, count, depth + 1)?;
                MetaValue::SkippedArray { count }
            } else {
                let cap = (count as usize).min(MAX_PREALLOC_ARRAY_ELEMS);
                let mut items = Vec::with_capacity(cap);
                for _ in 0..count {
                    items.push(read_value(rd, elem_type, depth + 1)?);
                }
                MetaValue::Array(items)
            }
        }
        10 => MetaValue::U64(rd.read_u64()?),
        11 => MetaValue::I64(rd.read_u64()? as i64),
        12 => MetaValue::F64(f64::from_bits(rd.read_u64()?)),
        other => bail!("unknown GGUF metadata type: {other}"),
    })
}

fn keep_metadata_key(key: &str) -> bool {
    key.starts_with("general.")
        || key.starts_with("split.")
        || key == "tokenizer.chat_template"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".attention.sliding_window")
        || key.contains(".ssm.")
        || key.ends_with(".kv_lora_rank")
}

/// Inspect a GGUF v2/v3 file without reading tensor payloads.
pub fn inspect_gguf(path: impl AsRef<Path>) -> Result<GgufSummary> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let file_size = file.metadata()?.len();
    let mut rd = Reader::new(file, file_size);

    let mut magic = [0u8; 4];
    rd.inner
        .read_exact(&mut magic)
        .with_context(|| format!("not a GGUF file (too short): {}", path.display()))?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file (bad magic)");
    }
    let version = rd.read_u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version: {version}");
    }

    let tensor_count = rd.read_u64()?;
    let kv_count = rd.read_u64()?;
    if tensor_count > MAX_TENSORS {
        bail!("GGUF tensor count {tensor_count} exceeds sanity cap {MAX_TENSORS}");
    }
    if kv_count > MAX_METADATA_KV {
        bail!("GGUF metadata count {kv_count} exceeds sanity cap {MAX_METADATA_KV}");
    }

    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let key = rd.read_string()?;
        let vtype = rd.read_u32()?;
        if keep_metadata_key(&key) {
            let value = read_value(&mut rd, vtype, 0)
                .with_context(|| format!("failed to read metadata key `{key}`"))?;
            metadata.insert(key, value);
        } else {
            skip_value(&mut rd, vtype, 0)
                .with_context(|| format!("failed to skip metadata key `{key}`"))?;
        }
    }

    let remaining = rd.remaining_bytes()?;
    let min_table_bytes = tensor_count
        .checked_mul(MIN_TENSOR_ENTRY_BYTES)
        .context("GGUF tensor table size overflow")?;
    if min_table_bytes > remaining {
        bail!(
            "truncated GGUF: tensor count {tensor_count} requires at least {min_table_bytes} bytes, only {remaining} remain"
        );
    }

    let mut tensors = Vec::with_capacity((tensor_count as usize).min(MAX_PREALLOC_TENSORS));
    for index in 0..tensor_count {
        let name = rd
            .read_string()
            .with_context(|| format!("failed to read name of tensor #{index}"))?;
        let n_dims = rd.read_u32()?;
        if n_dims > MAX_TENSOR_DIMS {
            bail!("tensor `{name}` has too many dimensions: {n_dims}");
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(rd.read_u64()?);
        }
        let ggml_type = rd.read_u32()?;
        let offset = rd.read_u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            est_bytes: 0,
        });
    }

    let alignment = match metadata.get("general.alignment") {
        Some(value) => {
            let align = value
                .as_u64()
                .context("invalid general.alignment metadata type (expected unsigned integer)")?;
            if align == 0 || align > MAX_ALIGNMENT || !align.is_power_of_two() {
                bail!(
                    "invalid GGUF alignment {align}: must be a non-zero power of two <= {MAX_ALIGNMENT}"
                );
            }
            align
        }
        None => 32,
    };

    let cursor = rd.inner.stream_position()?;
    let remainder = cursor % alignment;
    let tensor_data_start = if remainder == 0 {
        cursor
    } else {
        cursor
            .checked_add(alignment - remainder)
            .context("GGUF tensor data offset overflow")?
    };
    if !tensors.is_empty() && tensor_data_start > file_size {
        bail!(
            "truncated GGUF: tensor data starts at {tensor_data_start}, file size is {file_size}"
        );
    }

    // Offset gaps stay valid for every ggml_type, including new quantization schemes.
    let data_len = file_size.saturating_sub(tensor_data_start);
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for pos in 0..order.len() {
        let idx = order[pos];
        let start = tensors[idx].offset;
        let end = if pos + 1 < order.len() {
            tensors[order[pos + 1]].offset.min(data_len)
        } else {
            data_len
        };
        tensors[idx].est_bytes = end.saturating_sub(start);
    }

    let arch = metadata
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let get_u32 = |key: &str| metadata.get(key).and_then(MetaValue::as_u32);
    let get_u32_or_max = |key: &str| match metadata.get(key) {
        Some(MetaValue::Array(items)) => items.iter().filter_map(MetaValue::as_u32).max(),
        Some(value) => value.as_u32(),
        None => None,
    };

    let block_count = get_u32(&key("block_count")).unwrap_or(0);
    if block_count > MAX_BLOCK_COUNT {
        bail!("GGUF block_count {block_count} exceeds sanity cap {MAX_BLOCK_COUNT}");
    }
    let head_count = get_u32(&key("attention.head_count")).unwrap_or(0);
    let hk_key = key("attention.head_count_kv");
    let (head_count_kv, head_count_kv_per_layer) = match metadata.get(&hk_key) {
        Some(MetaValue::Array(items)) => match items
            .iter()
            .map(MetaValue::as_u32)
            .collect::<Option<Vec<u32>>>()
            .filter(|values| !values.is_empty())
        {
            Some(values) => {
                let uniform = values.iter().all(|&v| v == values[0]);
                let primary = if uniform {
                    values[0]
                } else {
                    values.iter().copied().max().unwrap_or(head_count)
                };
                (primary, Some(values))
            }
            None => (head_count, None),
        },
        Some(value) => (value.as_u32().unwrap_or(head_count), None),
        None => (head_count, None),
    };

    let embedding_length = get_u32(&key("embedding_length")).unwrap_or(0);
    let fallback_head_dim = embedding_length.checked_div(head_count).unwrap_or(0);
    let key_dim = get_u32_or_max(&key("attention.key_length")).unwrap_or(fallback_head_dim);
    let value_dim = get_u32_or_max(&key("attention.value_length")).unwrap_or(key_dim);
    let sliding_window = get_u32_or_max(&key("attention.sliding_window")).filter(|&v| v > 0);
    let split_no = get_u32("split.no");
    let split_count = get_u32("split.count");
    let chat_template = metadata
        .get("tokenizer.chat_template")
        .and_then(MetaValue::as_str)
        .map(str::to_owned);

    Ok(GgufSummary {
        version,
        alignment,
        file_size,
        tensor_data_start,
        architecture: arch,
        block_count,
        head_count,
        head_count_kv,
        head_count_kv_per_layer,
        key_dim,
        value_dim,
        sliding_window,
        split_no,
        split_count,
        chat_template,
        tensors,
        metadata,
    })
}
