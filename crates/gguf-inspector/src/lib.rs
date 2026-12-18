//! Fast, read-only GGUF header inspection for NyArness.
//!
//! The parser reads only the header, metadata and tensor table. Tensor payloads are
//! never loaded. Sizes are derived from tensor offsets, so unknown `ggml_type` values
//! (new quantization schemes) do not break inspection.

mod estimate;
mod parse;

pub use estimate::{
    KvEstimateRange, LayerBytes, TensorGroup, classify_tensor, estimate_kv_per_layer,
    estimate_kv_range, estimate_kv_total, kv_bytes_per_elem, kv_estimate_caveat,
    kv_estimate_is_approximate, layer_breakdown, layer_weight_bytes, total_tensor_bytes,
};
pub use parse::{GgufSummary, MetaValue, TensorInfo, inspect_gguf};
