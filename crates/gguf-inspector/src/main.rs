use anyhow::{Context, Result, bail};
use gguf_inspector::{
    GgufSummary, TensorGroup, classify_tensor, estimate_kv_per_layer, estimate_kv_range,
    estimate_kv_total, inspect_gguf, kv_estimate_caveat, kv_estimate_is_approximate,
    layer_breakdown, total_tensor_bytes,
};
use std::path::PathBuf;

const HELP: &str = "\
NyArness GGUF inspector

USAGE:
    gguf-inspector <MODEL.gguf> [OPTIONS]

OPTIONS:
    --json           Print the full summary as JSON
    --n-ctx <N>      Context size for the KV estimate (default: 4096)
    --kv-k <TYPE>    KV cache key type: f16, q8_0, q4_0, ... (default: f16)
    --kv-v <TYPE>    KV cache value type (default: f16)
    -h, --help       Show this help
";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Args {
    path: PathBuf,
    json: bool,
    n_ctx: u32,
    kv_k: String,
    kv_v: String,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<Args>> {
    let mut path = None;
    let mut json = false;
    let mut n_ctx = 4096u32;
    let mut kv_k = "f16".to_owned();
    let mut kv_v = "f16".to_owned();

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--json" => json = true,
            "--n-ctx" => {
                let value = iter.next().context("--n-ctx requires a value")?;
                n_ctx = value
                    .parse()
                    .with_context(|| format!("invalid --n-ctx value: {value}"))?;
            }
            "--kv-k" => kv_k = iter.next().context("--kv-k requires a value")?,
            "--kv-v" => kv_v = iter.next().context("--kv-v requires a value")?,
            other if other.starts_with('-') => bail!("unknown option: {other}"),
            other => {
                if path.is_some() {
                    bail!("unexpected extra argument: {other}");
                }
                path = Some(PathBuf::from(other));
            }
        }
    }

    let path = path.context("missing <MODEL.gguf> argument (try --help)")?;
    Ok(Some(Args {
        path,
        json,
        n_ctx,
        kv_k,
        kv_v,
    }))
}

fn fmt_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn print_human(summary: &GgufSummary, args: &Args) {
    println!("NyArness GGUF inspector");
    println!("  file:           {}", args.path.display());
    println!("  format:         GGUF v{}", summary.version);
    println!("  architecture:   {}", summary.architecture);
    println!(
        "  file size:      {} ({} bytes)",
        fmt_bytes(summary.file_size),
        summary.file_size
    );
    println!(
        "  tensor data:    starts at {} bytes, alignment {}",
        summary.tensor_data_start, summary.alignment
    );
    println!("  tensors:        {}", summary.tensors.len());
    println!(
        "  blocks:         {}, heads {}, kv heads {}, key dim {}, value dim {}",
        summary.block_count,
        summary.head_count,
        summary.head_count_kv,
        summary.key_dim,
        summary.value_dim
    );
    if let Some(sw) = summary.sliding_window {
        println!("  sliding window: {sw}");
    }
    if let Some(count) = summary.split_count
        && count > 1
    {
        let shard = summary.split_no.map(|no| no + 1).unwrap_or(1);
        println!("  shard:          {shard} / {count} (weights in this file only)");
    }
    println!(
        "  chat template:  {}",
        if summary.chat_template.is_some() {
            "present"
        } else {
            "none"
        }
    );

    let per_layer = estimate_kv_per_layer(summary, args.n_ctx, &args.kv_k, &args.kv_v);
    let total = estimate_kv_total(summary, args.n_ctx, &args.kv_k, &args.kv_v);
    let range = estimate_kv_range(summary, args.n_ctx, &args.kv_k, &args.kv_v);
    println!(
        "  KV per layer:   {} ({} bytes; n_ctx={}, k={}, v={})",
        fmt_bytes(per_layer),
        per_layer,
        args.n_ctx,
        args.kv_k,
        args.kv_v
    );
    if range.min_bytes < range.max_bytes {
        println!(
            "  KV total:       {}..{} ({}..{} bytes; min=all SWA, max=full n_ctx)",
            fmt_bytes(range.min_bytes),
            fmt_bytes(range.max_bytes),
            range.min_bytes,
            range.max_bytes
        );
    } else {
        println!("  KV total:       {} ({} bytes)", fmt_bytes(total), total);
    }
    let quality = if kv_estimate_is_approximate(summary) {
        format!(
            "approximate: {}",
            kv_estimate_caveat(summary).unwrap_or("non-standard architecture")
        )
    } else {
        "standard attention formula".to_owned()
    };
    println!("  KV estimate:    {quality}");

    let mut embed = 0u64;
    let mut output = 0u64;
    let mut misc = 0u64;
    for tensor in &summary.tensors {
        match classify_tensor(&tensor.name) {
            TensorGroup::Embed => embed = embed.saturating_add(tensor.est_bytes),
            TensorGroup::Output => output = output.saturating_add(tensor.est_bytes),
            TensorGroup::Misc => misc = misc.saturating_add(tensor.est_bytes),
            _ => {}
        }
    }
    println!(
        "  weights:        total {} | embed {} | output {} | misc {}",
        fmt_bytes(total_tensor_bytes(summary)),
        fmt_bytes(embed),
        fmt_bytes(output),
        fmt_bytes(misc)
    );

    let breakdown = layer_breakdown(summary);
    if !breakdown.is_empty() {
        println!("  layers (on-disk tensor bytes incl. padding):");
        for (i, layer) in breakdown.iter().enumerate() {
            println!(
                "    blk.{i:<3} total {:>10} | attn {:>10} | ffn {:>10} | moe_exps {:>10} | other {:>10}",
                fmt_bytes(layer.total()),
                fmt_bytes(layer.attn),
                fmt_bytes(layer.ffn),
                fmt_bytes(layer.moe_exps),
                fmt_bytes(layer.other),
            );
        }
    }
}

fn run() -> Result<()> {
    let Some(args) = parse_args(std::env::args().skip(1))? else {
        println!("{HELP}");
        return Ok(());
    };
    let summary = inspect_gguf(&args.path)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        print_human(&summary, &args);
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("gguf-inspector: {err:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_defaults_and_options() {
        let args = parse_args(strings(&["model.gguf"])).unwrap().unwrap();
        assert_eq!(args.path, PathBuf::from("model.gguf"));
        assert_eq!(args.n_ctx, 4096);
        assert_eq!(args.kv_k, "f16");
        assert!(!args.json);

        let args = parse_args(strings(&[
            "model.gguf",
            "--json",
            "--n-ctx",
            "32768",
            "--kv-k",
            "q8_0",
            "--kv-v",
            "q4_0",
        ]))
        .unwrap()
        .unwrap();
        assert!(args.json);
        assert_eq!(args.n_ctx, 32768);
        assert_eq!(args.kv_k, "q8_0");
        assert_eq!(args.kv_v, "q4_0");
    }

    #[test]
    fn rejects_missing_model_and_bad_flags() {
        assert!(parse_args(strings(&[])).is_err());
        assert!(parse_args(strings(&["--nope"])).is_err());
        assert!(parse_args(strings(&["a.gguf", "b.gguf"])).is_err());
        assert!(parse_args(strings(&["a.gguf", "--n-ctx", "many"])).is_err());
        assert!(parse_args(strings(&["--help"])).unwrap().is_none());
    }

    #[test]
    fn formats_binary_units() {
        assert_eq!(fmt_bytes(512), "512 B");
        assert_eq!(fmt_bytes(1024), "1.0 KiB");
        assert_eq!(fmt_bytes(1024 * 1024), "1.0 MiB");
        assert_eq!(fmt_bytes(3 * 1024 * 1024 * 1024 / 2), "1.50 GiB");
    }
}
