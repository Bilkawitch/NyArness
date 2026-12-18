use crate::parse::GgufSummary;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorGroup {
    /// `token_embd.*`
    Embed,
    /// `output_norm.*`, `output.*`
    Output,
    /// `blk.i.attn_*`
    LayerAttn {
        i: u32,
    },
    /// Dense `blk.i.ffn_*` tensors, including MoE routers.
    LayerFfn {
        i: u32,
    },
    /// MoE expert tensors `blk.i.ffn_*_exps` that can be kept on CPU via `-ot`.
    LayerMoeExps {
        i: u32,
    },
    /// Any other tensor that belongs to `blk.i.*`.
    LayerOther {
        i: u32,
    },
    Misc,
}

/// Classify a GGUF tensor name into the groups used by the memory map and layer stack.
pub fn classify_tensor(name: &str) -> TensorGroup {
    if name == "token_embd" || name.starts_with("token_embd.") {
        return TensorGroup::Embed;
    }
    if name == "output_norm"
        || name.starts_with("output_norm.")
        || name == "output"
        || name.starts_with("output.")
    {
        return TensorGroup::Output;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return TensorGroup::Misc;
    };
    let Some((index, tail)) = rest.split_once('.') else {
        return TensorGroup::Misc;
    };
    let Ok(i) = index.parse::<u32>() else {
        return TensorGroup::Misc;
    };
    if tail.starts_with("attn_") {
        TensorGroup::LayerAttn { i }
    } else if tail.starts_with("ffn_") {
        if tail.contains("_exps") {
            TensorGroup::LayerMoeExps { i }
        } else {
            TensorGroup::LayerFfn { i }
        }
    } else {
        TensorGroup::LayerOther { i }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerBytes {
    pub attn: u64,
    pub ffn: u64,
    pub moe_exps: u64,
    pub other: u64,
}

impl LayerBytes {
    pub fn total(&self) -> u64 {
        self.attn
            .saturating_add(self.ffn)
            .saturating_add(self.moe_exps)
            .saturating_add(self.other)
    }
}

/// Sum estimated tensor bytes per `blk.i` (length = `summary.block_count`).
pub fn layer_breakdown(summary: &GgufSummary) -> Vec<LayerBytes> {
    let mut layers = vec![LayerBytes::default(); summary.block_count as usize];
    for tensor in &summary.tensors {
        let (i, add): (u32, fn(&mut LayerBytes, u64)) = match classify_tensor(&tensor.name) {
            TensorGroup::LayerAttn { i } => (i, |l, b| l.attn = l.attn.saturating_add(b)),
            TensorGroup::LayerFfn { i } => (i, |l, b| l.ffn = l.ffn.saturating_add(b)),
            TensorGroup::LayerMoeExps { i } => {
                (i, |l, b| l.moe_exps = l.moe_exps.saturating_add(b))
            }
            TensorGroup::LayerOther { i } => (i, |l, b| l.other = l.other.saturating_add(b)),
            TensorGroup::Embed | TensorGroup::Output | TensorGroup::Misc => continue,
        };
        if let Some(layer) = layers.get_mut(i as usize) {
            add(layer, tensor.est_bytes);
        }
    }
    layers
}

pub fn layer_weight_bytes(summary: &GgufSummary) -> Vec<u64> {
    layer_breakdown(summary)
        .iter()
        .map(LayerBytes::total)
        .collect()
}

pub fn total_tensor_bytes(summary: &GgufSummary) -> u64 {
    summary
        .tensors
        .iter()
        .fold(0u64, |acc, t| acc.saturating_add(t.est_bytes))
}

/// Bytes per KV element for common llama.cpp cache types. Unknown types fall back to f16 (2.0).
pub fn kv_bytes_per_elem(kv_type: &str) -> f64 {
    let ty = kv_type.trim();
    if ty.eq_ignore_ascii_case("f32") {
        4.0
    } else if ty.eq_ignore_ascii_case("f16") || ty.eq_ignore_ascii_case("bf16") {
        2.0
    } else if ty.eq_ignore_ascii_case("q8_0") {
        34.0 / 32.0
    } else if ty.eq_ignore_ascii_case("q4_0") || ty.eq_ignore_ascii_case("iq4_nl") {
        18.0 / 32.0
    } else if ty.eq_ignore_ascii_case("q4_1") {
        20.0 / 32.0
    } else if ty.eq_ignore_ascii_case("q5_0") {
        22.0 / 32.0
    } else if ty.eq_ignore_ascii_case("q5_1") {
        24.0 / 32.0
    } else {
        2.0
    }
}

fn effective_ctx(summary: &GgufSummary, n_ctx: u32) -> u64 {
    match summary.sliding_window {
        Some(sw) if sw > 0 => n_ctx.min(sw) as u64,
        _ => n_ctx as u64,
    }
}

/// Estimated KV cache bytes for one layer, assuming uniform attention layers.
pub fn estimate_kv_per_layer(summary: &GgufSummary, n_ctx: u32, kv_k: &str, kv_v: &str) -> u64 {
    let ctx = effective_ctx(summary, n_ctx) as f64;
    let kv_heads = summary.head_count_kv as f64;
    let k_bytes = ctx * kv_heads * summary.key_dim as f64 * kv_bytes_per_elem(kv_k);
    let v_bytes = ctx * kv_heads * summary.value_dim as f64 * kv_bytes_per_elem(kv_v);
    (k_bytes + v_bytes).ceil() as u64
}

/// Estimated KV cache bytes for all `block_count` layers.
pub fn estimate_kv_total(summary: &GgufSummary, n_ctx: u32, kv_k: &str, kv_v: &str) -> u64 {
    estimate_kv_per_layer(summary, n_ctx, kv_k, kv_v).saturating_mul(summary.block_count as u64)
}

/// Returns why the KV formula is only approximate for this model, or `None` when the
/// standard per-layer formula applies. UI should show this reason next to the estimate.
pub fn kv_estimate_caveat(summary: &GgufSummary) -> Option<&'static str> {
    if let Some(values) = &summary.head_count_kv_per_layer
        && values.iter().any(|&v| v != values[0])
    {
        return Some("per-layer head_count_kv differs between layers");
    }
    if summary.head_count_kv == 0 || summary.key_dim == 0 || summary.value_dim == 0 {
        return Some("missing attention dimensions");
    }
    if summary.sliding_window.is_some() {
        return Some("sliding-window attention may apply to only some layers");
    }
    if summary.metadata.keys().any(|k| k.contains(".ssm.")) {
        return Some("recurrent/SSM model: KV formula does not model state memory");
    }
    let arch = summary.architecture.to_ascii_lowercase();
    if arch.contains("mamba") || arch.contains("rwkv") {
        return Some("recurrent/SSM model: KV formula does not model state memory");
    }
    if summary
        .metadata
        .keys()
        .any(|k| k.ends_with(".kv_lora_rank"))
        || arch.contains("deepseek")
    {
        return Some("MLA-style attention: KV cache is compressed, formula is approximate");
    }
    None
}

pub fn kv_estimate_is_approximate(summary: &GgufSummary) -> bool {
    kv_estimate_caveat(summary).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_type_sizes_are_known_and_case_insensitive() {
        assert_eq!(kv_bytes_per_elem("f32"), 4.0);
        assert_eq!(kv_bytes_per_elem("F16"), 2.0);
        assert_eq!(kv_bytes_per_elem("q8_0"), 34.0 / 32.0);
        assert_eq!(kv_bytes_per_elem("Q4_0"), 18.0 / 32.0);
        assert_eq!(kv_bytes_per_elem("unknown"), 2.0);
    }

    #[test]
    fn tensors_are_classified_for_memory_map() {
        assert_eq!(classify_tensor("token_embd.weight"), TensorGroup::Embed);
        assert_eq!(classify_tensor("output_norm.weight"), TensorGroup::Output);
        assert_eq!(classify_tensor("output.weight"), TensorGroup::Output);
        assert_eq!(
            classify_tensor("blk.12.attn_output.weight"),
            TensorGroup::LayerAttn { i: 12 }
        );
        assert_eq!(
            classify_tensor("blk.12.ffn_gate_inp.weight"),
            TensorGroup::LayerFfn { i: 12 }
        );
        assert_eq!(
            classify_tensor("blk.12.ffn_up_exps.weight"),
            TensorGroup::LayerMoeExps { i: 12 }
        );
        assert_eq!(
            classify_tensor("blk.12.ssm_in.weight"),
            TensorGroup::LayerOther { i: 12 }
        );
        assert_eq!(classify_tensor("some.other.tensor"), TensorGroup::Misc);
        assert_eq!(classify_tensor("blk.x.attn_q.weight"), TensorGroup::Misc);
    }
}
