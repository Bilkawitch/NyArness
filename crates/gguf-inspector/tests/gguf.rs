use gguf_inspector::{
    GgufSummary, MetaValue, TensorGroup, classify_tensor, estimate_kv_per_layer, estimate_kv_range,
    estimate_kv_total, inspect_gguf, kv_estimate_caveat, kv_estimate_is_approximate,
    layer_breakdown, layer_weight_bytes, total_tensor_bytes,
};

const MIB: u64 = 1024 * 1024;

enum Kv {
    Str(String, String),
    U32(String, u32),
    StrArray(String, Vec<String>),
    U32Array(String, Vec<u32>),
    UnknownType(String, u32),
}

impl Kv {
    fn str(key: &str, value: &str) -> Self {
        Self::Str(key.into(), value.into())
    }
    fn u32(key: &str, value: u32) -> Self {
        Self::U32(key.into(), value)
    }
    fn str_array(key: &str, values: &[&str]) -> Self {
        Self::StrArray(key.into(), values.iter().map(|s| (*s).into()).collect())
    }
    fn u32_array(key: &str, values: &[u32]) -> Self {
        Self::U32Array(key.into(), values.to_vec())
    }
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Str(key, value) => {
                write_string(out, key);
                out.extend_from_slice(&8u32.to_le_bytes());
                write_string(out, value);
            }
            Self::U32(key, value) => {
                write_string(out, key);
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&value.to_le_bytes());
            }
            Self::StrArray(key, values) => {
                write_string(out, key);
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in values {
                    write_string(out, value);
                }
            }
            Self::U32Array(key, values) => {
                write_string(out, key);
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in values {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            Self::UnknownType(key, vtype) => {
                write_string(out, key);
                out.extend_from_slice(&vtype.to_le_bytes());
                out.push(0);
            }
        }
    }
}

struct TensorSpec {
    name: &'static str,
    dims: &'static [u64],
    ggml_type: u32,
    offset: u64,
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn build(
    version: u32,
    explicit_alignment: Option<u32>,
    kvs: &[Kv],
    tensors: &[TensorSpec],
    data_len: usize,
) -> Vec<u8> {
    let kv_count = kvs.len() + usize::from(explicit_alignment.is_some());
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kv_count as u64).to_le_bytes());

    if let Some(alignment) = explicit_alignment {
        Kv::u32("general.alignment", alignment).write(&mut out);
    }
    for kv in kvs {
        kv.write(&mut out);
    }
    for tensor in tensors {
        write_string(&mut out, tensor.name);
        out.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for dim in tensor.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        out.extend_from_slice(&tensor.offset.to_le_bytes());
    }

    let alignment = explicit_alignment.unwrap_or(32) as usize;
    while out.len() % alignment != 0 {
        out.push(0);
    }
    out.resize(out.len() + data_len, 0);
    out
}

fn inspect_bytes(bytes: &[u8]) -> anyhow::Result<GgufSummary> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.gguf");
    std::fs::write(&path, bytes).unwrap();
    inspect_gguf(&path)
}

fn tensor<'a>(summary: &'a GgufSummary, name: &str) -> &'a gguf_inspector::TensorInfo {
    summary
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
}

fn llama_v3() -> Vec<u8> {
    let big_ids: Vec<u32> = (0..4097).collect();
    let kvs = [
        Kv::str("general.architecture", "llama"),
        Kv::str("general.name", "Synthetic Test"),
        Kv::u32("llama.block_count", 2),
        Kv::u32("llama.context_length", 8192),
        Kv::u32("llama.embedding_length", 64),
        Kv::u32("llama.attention.head_count", 4),
        Kv::u32("llama.attention.head_count_kv", 2),
        Kv::u32("llama.attention.key_length", 16),
        Kv::u32("llama.attention.value_length", 16),
        Kv::str(
            "tokenizer.chat_template",
            "{% for m in messages %}{{ m.content }}{% endfor %}",
        ),
        Kv::str_array("tokenizer.ggml.tokens", &["<s>", "</s>", "hello"]),
        Kv::str_array("general.tags", &["test", "synthetic"]),
        Kv::U32Array("general.big_ids".into(), big_ids),
    ];
    let tensors = [
        TensorSpec {
            name: "token_embd.weight",
            dims: &[64, 32],
            ggml_type: 0,
            offset: 0,
        },
        TensorSpec {
            name: "blk.1.ffn_down.weight",
            dims: &[64, 64],
            ggml_type: 1,
            offset: 384,
        },
        TensorSpec {
            name: "output.weight",
            dims: &[64, 32],
            ggml_type: 0,
            offset: 512,
        },
        TensorSpec {
            name: "blk.0.ffn_gate_exps.weight",
            dims: &[64, 64, 4],
            ggml_type: 12,
            offset: 128,
        },
        // Unknown/new quantization type must not break inspection.
        TensorSpec {
            name: "blk.1.ssm_in.weight",
            dims: &[64, 64],
            ggml_type: 99,
            offset: 320,
        },
        TensorSpec {
            name: "output_norm.weight",
            dims: &[64],
            ggml_type: 0,
            offset: 448,
        },
        TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: &[64, 64],
            ggml_type: 2,
            offset: 64,
        },
        TensorSpec {
            name: "blk.1.attn_q.weight",
            dims: &[64, 64],
            ggml_type: 2,
            offset: 256,
        },
        TensorSpec {
            name: "blk.0.ffn_gate.weight",
            dims: &[64, 64],
            ggml_type: 1,
            offset: 192,
        },
    ];
    build(3, Some(32), &kvs, &tensors, 640)
}

#[test]
fn parses_v3_header_tensors_and_offsets() {
    let bytes = llama_v3();
    let summary = inspect_bytes(&bytes).unwrap();

    assert_eq!(summary.version, 3);
    assert_eq!(summary.alignment, 32);
    assert_eq!(summary.architecture, "llama");
    assert_eq!(summary.block_count, 2);
    assert_eq!(summary.head_count, 4);
    assert_eq!(summary.head_count_kv, 2);
    assert_eq!(summary.head_count_kv_per_layer, None);
    assert_eq!(summary.key_dim, 16);
    assert_eq!(summary.value_dim, 16);
    assert_eq!(summary.sliding_window, None);
    assert_eq!(summary.tensors.len(), 9);
    assert_eq!(summary.file_size - summary.tensor_data_start, 640);
    assert_eq!(summary.tensor_data_start % 32, 0);
    assert_eq!(summary.file_size, bytes.len() as u64);

    // Sizes come from gap between offsets, including out-of-order tensor entries.
    assert_eq!(tensor(&summary, "token_embd.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.0.attn_q.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.0.ffn_gate_exps.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.0.ffn_gate.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.1.attn_q.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.1.ssm_in.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "blk.1.ffn_down.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "output_norm.weight").est_bytes, 64);
    assert_eq!(tensor(&summary, "output.weight").est_bytes, 128);
    assert_eq!(tensor(&summary, "blk.1.ssm_in.weight").ggml_type, 99);
    assert_eq!(total_tensor_bytes(&summary), 640);
}

#[test]
fn keeps_only_needed_metadata_and_skips_huge_arrays() {
    let summary = inspect_bytes(&llama_v3()).unwrap();

    assert_eq!(
        summary.metadata.get("general.name"),
        Some(&MetaValue::Str("Synthetic Test".into()))
    );
    assert!(matches!(
        summary.metadata.get("tokenizer.chat_template"),
        Some(MetaValue::Str(s)) if s.contains("messages")
    ));
    assert_eq!(
        summary
            .chat_template
            .as_deref()
            .map(|s| s.contains("messages")),
        Some(true)
    );
    assert!(matches!(
        summary.metadata.get("general.tags"),
        Some(MetaValue::Array(items)) if items.len() == 2
    ));
    assert_eq!(
        summary.metadata.get("general.big_ids"),
        Some(&MetaValue::SkippedArray { count: 4097 })
    );
    assert!(!summary.metadata.contains_key("tokenizer.ggml.tokens"));
}

#[test]
fn groups_layers_and_estimates_kv_cache() {
    let summary = inspect_bytes(&llama_v3()).unwrap();

    let layers = layer_breakdown(&summary);
    assert_eq!(layers.len(), 2);
    assert_eq!(layers[0].attn, 64);
    assert_eq!(layers[0].ffn, 64);
    assert_eq!(layers[0].moe_exps, 64);
    assert_eq!(layers[0].other, 0);
    assert_eq!(layers[0].total(), 192);
    assert_eq!(layers[1].attn, 64);
    assert_eq!(layers[1].ffn, 64);
    assert_eq!(layers[1].moe_exps, 0);
    assert_eq!(layers[1].other, 64);
    assert_eq!(layers[1].total(), 192);
    assert_eq!(layer_weight_bytes(&summary), vec![192, 192]);

    assert_eq!(
        classify_tensor("blk.0.ffn_gate_exps.weight"),
        TensorGroup::LayerMoeExps { i: 0 }
    );

    // 8192 ctx * 2 kv heads * 16 dim * 2 bytes * (K + V)
    assert_eq!(
        estimate_kv_per_layer(&summary, 8192, "f16", "f16"),
        8192 * 2 * 16 * 4
    );
    assert_eq!(estimate_kv_total(&summary, 8192, "f16", "f16"), 2 * MIB);
    assert_eq!(
        estimate_kv_total(&summary, 8192, "q8_0", "q4_0"),
        2 * 425_984
    );
    assert_eq!(kv_estimate_caveat(&summary), None);
    assert!(!kv_estimate_is_approximate(&summary));
}

#[test]
fn parses_v2_defaults_fallback_dims_and_sliding_window() {
    let kvs = [
        Kv::str("general.architecture", "qwen2"),
        Kv::u32("qwen2.block_count", 1),
        Kv::u32("qwen2.embedding_length", 32),
        Kv::u32("qwen2.attention.head_count", 4),
        Kv::u32_array("qwen2.attention.head_count_kv", &[2]),
        Kv::u32("qwen2.attention.sliding_window", 1024),
    ];
    let tensors = [
        TensorSpec {
            name: "token_embd.weight",
            dims: &[32, 8],
            ggml_type: 0,
            offset: 0,
        },
        TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: &[32, 32],
            ggml_type: 0,
            offset: 32,
        },
    ];
    let bytes = build(2, None, &kvs, &tensors, 64);
    let summary = inspect_bytes(&bytes).unwrap();

    assert_eq!(summary.version, 2);
    assert_eq!(summary.alignment, 32);
    assert_eq!(summary.tensor_data_start % 32, 0);
    assert_eq!(summary.head_count, 4);
    assert_eq!(summary.head_count_kv, 2);
    assert_eq!(summary.head_count_kv_per_layer, Some(vec![2]));
    // key_dim falls back to embedding_length / head_count, value_dim to key_dim.
    assert_eq!(summary.key_dim, 8);
    assert_eq!(summary.value_dim, 8);
    assert_eq!(summary.sliding_window, Some(1024));
    assert_eq!(summary.chat_template, None);
    assert_eq!(layer_weight_bytes(&summary), vec![32]);

    // Conservative estimate uses full n_ctx (4096 * 2 * 8 * 4 = 262_144), while the range
    // reports the all-SWA floor (1024 * 2 * 8 * 4 = 65_536).
    assert_eq!(estimate_kv_per_layer(&summary, 4096, "f16", "f16"), 262_144);
    assert_eq!(estimate_kv_total(&summary, 4096, "f16", "f16"), 262_144);
    let range = estimate_kv_range(&summary, 4096, "f16", "f16");
    assert_eq!(range.min_bytes, 65_536);
    assert_eq!(range.max_bytes, 262_144);
    assert!(kv_estimate_is_approximate(&summary));
    assert!(
        kv_estimate_caveat(&summary)
            .unwrap()
            .contains("sliding-window")
    );
}

#[test]
fn supports_custom_alignment_and_per_layer_kv_heads() {
    let kvs = [
        Kv::str("general.architecture", "llama"),
        Kv::u32("llama.block_count", 2),
        Kv::u32("llama.embedding_length", 64),
        Kv::u32("llama.attention.head_count", 4),
        Kv::u32_array("llama.attention.head_count_kv", &[2, 0]),
    ];
    let tensors = [TensorSpec {
        name: "blk.0.attn_q.weight",
        dims: &[64, 64],
        ggml_type: 0,
        offset: 0,
    }];
    let bytes = build(3, Some(8), &kvs, &tensors, 8);
    let summary = inspect_bytes(&bytes).unwrap();

    assert_eq!(summary.alignment, 8);
    assert_eq!(summary.tensor_data_start % 8, 0);
    assert_eq!(summary.head_count_kv, 2);
    assert_eq!(summary.head_count_kv_per_layer, Some(vec![2, 0]));
    assert_eq!(summary.key_dim, 16);
    assert_eq!(summary.value_dim, 16);
    assert!(kv_estimate_is_approximate(&summary));
    assert!(
        kv_estimate_caveat(&summary)
            .unwrap()
            .contains("head_count_kv")
    );
    // Per-layer helper reports the max-head layer, while total sums exact per-layer heads:
    // layer 0 has 2 heads (6656 bytes), layer 1 has 0 heads (0 bytes).
    assert_eq!(estimate_kv_per_layer(&summary, 128, "q4_0", "q8_0"), 6656);
    assert_eq!(estimate_kv_total(&summary, 128, "q4_0", "q8_0"), 6656);
}

#[test]
fn rejects_bad_magic_version_and_unknown_metadata_type() {
    let mut bytes = llama_v3();
    bytes[..4].copy_from_slice(b"NOPE");
    assert!(
        inspect_bytes(&bytes)
            .unwrap_err()
            .to_string()
            .contains("bad magic")
    );

    let bytes = build(1, None, &[], &[], 0);
    assert!(
        inspect_bytes(&bytes)
            .unwrap_err()
            .to_string()
            .contains("unsupported GGUF version")
    );

    let kvs = [Kv::UnknownType("general.weird".into(), 77)];
    let bytes = build(3, None, &kvs, &[], 0);
    let err = inspect_bytes(&bytes).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("unknown GGUF metadata type"),
        "unexpected error: {msg}"
    );
}

#[test]
fn rejects_oversized_string_and_truncated_tensor_section() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&(16u64 * 1024 * 1024 + 1).to_le_bytes());
    let err = inspect_bytes(&bytes).unwrap_err().to_string();
    assert!(err.contains("exceeds cap"), "unexpected error: {err}");

    let tensors = [TensorSpec {
        name: "token_embd.weight",
        dims: &[4],
        ggml_type: 0,
        offset: 0,
    }];
    let mut bytes = build(3, Some(32), &[], &tensors, 0);
    bytes.pop().unwrap();
    let err = inspect_bytes(&bytes).unwrap_err().to_string();
    assert!(err.contains("truncated GGUF"), "unexpected error: {err}");
}

#[test]
fn rejects_invalid_alignment_and_absurd_tensor_count() {
    for bad in [0u32, 3, 24] {
        let kvs = [Kv::u32("general.alignment", bad)];
        let bytes = build(3, None, &kvs, &[], 0);
        let err = inspect_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains("invalid GGUF alignment"), "align={bad}: {err}");
    }

    let kvs = [Kv::str("general.alignment", "32")];
    let bytes = build(3, None, &kvs, &[], 0);
    let err = inspect_bytes(&bytes).unwrap_err().to_string();
    assert!(
        err.contains("invalid general.alignment metadata type"),
        "unexpected error: {err}"
    );

    // Claims 500_000 tensors in a 24-byte file: must fail before preallocating.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&500_000u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let err = inspect_bytes(&bytes).unwrap_err().to_string();
    assert!(err.contains("truncated GGUF"), "unexpected error: {err}");
}

#[test]
fn keeps_split_metadata_infers_missing_block_count_and_handles_empty_kv_heads() {
    let kvs = [
        Kv::str("general.architecture", "llama"),
        Kv::u32("split.no", 0),
        Kv::u32("split.count", 2),
        Kv::u32("llama.embedding_length", 64),
        Kv::u32("llama.attention.head_count", 4),
    ];
    let tensors = [TensorSpec {
        name: "blk.2.attn_q.weight",
        dims: &[64, 64],
        ggml_type: 0,
        offset: 0,
    }];
    let bytes = build(3, Some(32), &kvs, &tensors, 64);
    let mut summary = inspect_bytes(&bytes).unwrap();
    assert_eq!(summary.split_no, Some(0));
    assert_eq!(summary.split_count, Some(2));
    assert!(summary.metadata.contains_key("split.count"));

    // block_count was omitted (0), yet blk.2 is still included in layer_breakdown.
    let layers = layer_breakdown(&summary);
    assert_eq!(layers.len(), 3);
    assert_eq!(layers[2].attn, 64);

    // Empty per-layer head_count_kv vec must never panic.
    summary.head_count_kv_per_layer = Some(Vec::new());
    let _ = kv_estimate_caveat(&summary);
}
