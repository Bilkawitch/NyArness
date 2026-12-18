//! Real GGUF header metadata attached to `ModelSpec` when inspected via `gguf-inspector`.
//!
//! No tensor payloads are read; memory sizes come directly from header offset gaps and
//! `gguf_inspector` estimation helpers.

use core_ipc::TensorOverride;
use gguf_inspector::{
    GgufSummary, KvEstimateRange, LayerBytes, TensorGroup, classify_tensor, estimate_kv_range,
    kv_bytes_per_elem, kv_estimate_caveat, layer_breakdown, total_tensor_bytes,
};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[cfg_attr(feature = "demo", allow(dead_code))]
#[derive(Debug, Clone)]
pub struct GgufModelData {
    pub path: PathBuf,
    pub fingerprint: String,
    pub summary: Arc<GgufSummary>,
    pub embed_bytes: u64,
    pub output_bytes: u64,
    pub misc_bytes: u64,
    pub total_weight_bytes: u64,
    pub layers: Vec<LayerBytes>,
    pub kv_caveat: Option<&'static str>,
}

#[cfg_attr(feature = "demo", allow(dead_code))]
impl GgufModelData {
    pub fn from_summary(path: PathBuf, summary: GgufSummary) -> Self {
        let mut embed_bytes = 0u64;
        let mut output_bytes = 0u64;
        let mut misc_bytes = 0u64;
        for tensor in &summary.tensors {
            match classify_tensor(&tensor.name) {
                TensorGroup::Embed => embed_bytes = embed_bytes.saturating_add(tensor.est_bytes),
                TensorGroup::Output => output_bytes = output_bytes.saturating_add(tensor.est_bytes),
                TensorGroup::Misc => misc_bytes = misc_bytes.saturating_add(tensor.est_bytes),
                TensorGroup::LayerAttn { .. }
                | TensorGroup::LayerFfn { .. }
                | TensorGroup::LayerMoeExps { .. }
                | TensorGroup::LayerOther { .. } => {}
            }
        }
        let total_weight_bytes = total_tensor_bytes(&summary);
        let layers = layer_breakdown(&summary);
        let kv_caveat = kv_estimate_caveat(&summary);
        let fingerprint = fingerprint_gguf(&summary);
        Self {
            path,
            fingerprint,
            summary: Arc::new(summary),
            embed_bytes,
            output_bytes,
            misc_bytes,
            total_weight_bytes,
            layers,
            kv_caveat,
        }
    }

    pub fn is_moe(&self) -> bool {
        self.layers.iter().any(|layer| layer.moe_exps > 0)
    }

    pub fn moe_exps_fraction(&self) -> f32 {
        let total: u64 = self.layers.iter().map(LayerBytes::total).sum();
        let moe: u64 = self.layers.iter().map(|layer| layer.moe_exps).sum();
        if total == 0 {
            0.0
        } else {
            (moe as f64 / total as f64) as f32
        }
    }

    pub fn kv_range(&self, n_ctx: u32, kv_type: &str) -> KvEstimateRange {
        estimate_kv_range(&self.summary, n_ctx, kv_type, kv_type)
    }

    /// Per-layer KV bytes at full `n_ctx` (conservative upper bound when SWA masks are unknown),
    /// using `head_count_kv_per_layer` when present.
    pub fn per_layer_kv_gib(&self, n_ctx: u32, kv_type: &str) -> Vec<f32> {
        let bpe = kv_bytes_per_elem(kv_type);
        let ctx = n_ctx as f64;
        let k_dim = self.summary.key_dim as f64;
        let v_dim = self.summary.value_dim as f64;
        (0..self.layers.len())
            .map(|i| {
                let heads = self
                    .summary
                    .head_count_kv_per_layer
                    .as_deref()
                    .and_then(|per_layer| per_layer.get(i).copied())
                    .unwrap_or(self.summary.head_count_kv) as f64;
                let bytes = ctx * heads * (k_dim + v_dim) * bpe;
                (bytes / GIB) as f32
            })
            .collect()
    }

    #[cfg(test)]
    pub fn layer_moe_cpu_bytes(&self, layer: usize) -> u64 {
        self.layers
            .get(layer)
            .map(|entry| entry.moe_exps)
            .unwrap_or(0)
    }

    pub fn display_name(&self) -> String {
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.summary.architecture.clone())
    }
}

/// Deterministic, path-independent FNV-1a 64-bit fingerprint built purely from GGUF
/// header fields and tensor descriptors (never reads tensor weights).
#[cfg_attr(feature = "demo", allow(dead_code))]
pub fn fingerprint_gguf(summary: &GgufSummary) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for &byte in bytes {
            *hash ^= u64::from(byte);
            *hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }

    feed(&mut hash, &summary.version.to_le_bytes());
    feed(&mut hash, &summary.file_size.to_le_bytes());
    feed(&mut hash, &summary.tensor_data_start.to_le_bytes());
    feed(&mut hash, summary.architecture.as_bytes());
    feed(&mut hash, &summary.block_count.to_le_bytes());
    feed(&mut hash, &summary.head_count.to_le_bytes());
    feed(&mut hash, &summary.head_count_kv.to_le_bytes());
    feed(&mut hash, &summary.key_dim.to_le_bytes());
    feed(&mut hash, &summary.value_dim.to_le_bytes());
    feed(&mut hash, &summary.split_no.unwrap_or(0).to_le_bytes());
    feed(&mut hash, &summary.split_count.unwrap_or(1).to_le_bytes());
    feed(&mut hash, &(summary.tensors.len() as u64).to_le_bytes());
    for tensor in &summary.tensors {
        feed(&mut hash, tensor.name.as_bytes());
        feed(&mut hash, &[0]);
        feed(&mut hash, &tensor.ggml_type.to_le_bytes());
        feed(&mut hash, &tensor.offset.to_le_bytes());
        for dim in &tensor.dims {
            feed(&mut hash, &dim.to_le_bytes());
        }
    }
    format!("{hash:016x}")
}

/// Builds llama.cpp `-ot` overrides pushing selected MoE layer experts to CPU.
#[cfg_attr(feature = "demo", allow(dead_code))]
pub fn build_moe_overrides(moe_cpu_layers: &HashSet<usize>) -> Vec<TensorOverride> {
    let mut layers: Vec<usize> = moe_cpu_layers.iter().copied().collect();
    layers.sort_unstable();
    layers
        .into_iter()
        .map(|layer| TensorOverride {
            pattern: format!(r"blk\.{layer}\.ffn_.*_exps"),
            device: "CPU".into(),
        })
        .collect()
}

#[cfg_attr(feature = "demo", allow(dead_code))]
pub fn overrides_hash(moe_cpu_layers: &HashSet<usize>) -> String {
    if moe_cpu_layers.is_empty() {
        return "none".into();
    }
    let mut layers: Vec<usize> = moe_cpu_layers.iter().copied().collect();
    layers.sort_unstable();
    let list = layers
        .into_iter()
        .map(|layer| layer.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("moe_cpu:{list}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_inspector::TensorInfo;
    use std::collections::HashMap;

    fn sample_summary(moe_bytes: u64) -> GgufSummary {
        GgufSummary {
            version: 3,
            alignment: 32,
            file_size: 1024,
            tensor_data_start: 128,
            architecture: "qwen3moe".into(),
            block_count: 2,
            head_count: 8,
            head_count_kv: 2,
            head_count_kv_per_layer: Some(vec![2, 0]),
            key_dim: 64,
            value_dim: 64,
            sliding_window: None,
            split_no: None,
            split_count: None,
            chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
            tensors: vec![
                TensorInfo {
                    name: "token_embd.weight".into(),
                    dims: vec![64, 16],
                    ggml_type: 0,
                    offset: 0,
                    est_bytes: 100,
                },
                TensorInfo {
                    name: "blk.0.attn_q.weight".into(),
                    dims: vec![64, 64],
                    ggml_type: 0,
                    offset: 100,
                    est_bytes: 50,
                },
                TensorInfo {
                    name: "blk.0.ffn_gate_exps.weight".into(),
                    dims: vec![64, 64, 4],
                    ggml_type: 12,
                    offset: 150,
                    est_bytes: moe_bytes,
                },
                TensorInfo {
                    name: "blk.1.attn_q.weight".into(),
                    dims: vec![64, 64],
                    ggml_type: 0,
                    offset: 150 + moe_bytes,
                    est_bytes: 50,
                },
                TensorInfo {
                    name: "output.weight".into(),
                    dims: vec![64, 16],
                    ggml_type: 0,
                    offset: 200 + moe_bytes,
                    est_bytes: 120,
                },
            ],
            metadata: HashMap::new(),
        }
    }

    #[test]
    fn builds_gguf_metadata_and_deterministic_fingerprint() {
        let a = GgufModelData::from_summary(PathBuf::from("C:/a/model.gguf"), sample_summary(300));
        let b = GgufModelData::from_summary(PathBuf::from("D:/b/other.gguf"), sample_summary(300));
        assert_eq!(a.fingerprint, b.fingerprint);
        assert!(a.is_moe());
        assert_eq!(a.embed_bytes, 100);
        assert_eq!(a.output_bytes, 120);
        assert_eq!(a.layer_moe_cpu_bytes(0), 300);
        assert_eq!(a.layer_moe_cpu_bytes(1), 0);

        // Layer 0 has 2 KV heads; layer 1 has 0 KV heads.
        let per_layer_kv = a.per_layer_kv_gib(1024, "f16");
        assert!(per_layer_kv[0] > 0.0);
        assert_eq!(per_layer_kv[1], 0.0);

        let overrides = build_moe_overrides(&HashSet::from([3, 1]));
        assert_eq!(overrides.len(), 2);
        assert_eq!(overrides[0].pattern, r"blk\.1\.ffn_.*_exps");
        assert_eq!(overrides[0].device, "CPU");
        assert_eq!(overrides_hash(&HashSet::from([3, 1])), "moe_cpu:1,3");
    }
}
