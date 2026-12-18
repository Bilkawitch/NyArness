//! Safe workspace filesystem tools backed by ripgrep crates (`ignore`, `grep-searcher`,
//! `grep-regex`). All paths are canonicalized against the allowed root to prevent traversal
//! and symlink escapes.

use crate::policy::truncate_output;
use anyhow::{Context, Result, anyhow, bail};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, SearcherBuilder};
use ignore::WalkBuilder;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Resolves `raw` inside `root` and rejects traversal/symlink escapes outside `root`.
pub fn safe_resolve(root: &Path, raw: &str, must_exist: bool) -> Result<PathBuf> {
    resolve_path(root, raw, must_exist, false)
}

/// Resolves `raw` relative to `root`, optionally allowing paths outside `root` (after
/// explicit user approval). Canonicalizes existing paths/ancestors to detect symlink targets.
pub fn resolve_path(
    root: &Path,
    raw: &str,
    must_exist: bool,
    allow_outside_root: bool,
) -> Result<PathBuf> {
    let canon_root = root
        .canonicalize()
        .with_context(|| format!("workspace root does not exist: {}", root.display()))?;
    let trimmed = raw.trim();
    let candidate = if trimmed.is_empty() || trimmed == "." {
        canon_root.clone()
    } else {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            let mut normalized = canon_root.clone();
            for comp in p.components() {
                match comp {
                    Component::CurDir => {}
                    Component::Normal(part) => normalized.push(part),
                    Component::ParentDir => {
                        let popped = normalized.pop();
                        if !allow_outside_root && (!popped || !normalized.starts_with(&canon_root))
                        {
                            bail!("path escapes workspace root: {raw}");
                        }
                    }
                    Component::RootDir | Component::Prefix(_) => {
                        bail!("unexpected absolute component in relative path: {raw}");
                    }
                }
            }
            normalized
        }
    };

    let resolved = if candidate.exists() {
        candidate
            .canonicalize()
            .with_context(|| format!("failed to canonicalize {}", candidate.display()))?
    } else if must_exist {
        bail!("path not found: {raw}");
    } else {
        // Walk up until an existing ancestor can be canonicalized to catch symlinked parents.
        let mut suffix: Vec<std::ffi::OsString> = Vec::new();
        let mut cur = candidate.as_path();
        let existing_ancestor = loop {
            if cur.exists() {
                break cur
                    .canonicalize()
                    .with_context(|| format!("failed to canonicalize {}", cur.display()))?;
            }
            let Some(name) = cur.file_name() else {
                bail!("cannot resolve path: {raw}");
            };
            suffix.push(name.to_owned());
            let Some(parent) = cur.parent() else {
                bail!("cannot resolve path: {raw}");
            };
            cur = parent;
        };
        if !allow_outside_root && !existing_ancestor.starts_with(&canon_root) {
            bail!("path escapes workspace root: {raw}");
        }
        let mut out = existing_ancestor;
        for part in suffix.into_iter().rev() {
            out.push(part);
        }
        out
    };

    if !allow_outside_root && !resolved.starts_with(&canon_root) {
        bail!("path escapes workspace root: {raw}");
    }
    Ok(resolved)
}

/// Returns `Some(resolved_path)` if `raw` resolves outside `root` (including via `..` or
/// symlinks), or `None` if it stays inside `root` or cannot be resolved.
pub fn outside_workspace_path(root: &Path, raw: &str) -> Option<PathBuf> {
    let canon_root = root.canonicalize().ok()?;
    let resolved = resolve_path(root, raw, false, true).ok()?;
    if resolved.starts_with(&canon_root) {
        None
    } else {
        Some(resolved)
    }
}

pub fn list_files(
    root: &Path,
    subdir: Option<&str>,
    max_entries: usize,
    allow_outside_root: bool,
) -> Result<String> {
    let base = resolve_path(root, subdir.unwrap_or("."), true, allow_outside_root)?;
    let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let limit = max_entries.clamp(1, 1000);
    let mut entries = Vec::new();
    let mut truncated = false;

    let walker = WalkBuilder::new(&base)
        .hidden(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .max_depth(Some(8))
        .build();

    for result in walker {
        let Ok(entry) = result else {
            continue;
        };
        if entry.path() == base {
            continue;
        }
        if entries.len() >= limit {
            truncated = true;
            break;
        }
        let rel = entry
            .path()
            .strip_prefix(&canon_root)
            .unwrap_or(entry.path());
        let suffix = if entry.file_type().is_some_and(|ft| ft.is_dir()) {
            "/"
        } else {
            ""
        };
        entries.push(format!(
            "{}{suffix}",
            rel.to_string_lossy().replace('\\', "/")
        ));
    }
    entries.sort();
    let mut out = if entries.is_empty() {
        "(empty directory)".into()
    } else {
        entries.join("\n")
    };
    if truncated {
        out.push_str(&format!("\n... [listing capped at {limit} entries]"));
    }
    Ok(out)
}

pub fn read_file_lines(
    root: &Path,
    path: &str,
    offset_line: usize,
    limit_lines: usize,
    max_bytes: usize,
    allow_outside_root: bool,
) -> Result<String> {
    let target = resolve_path(root, path, true, allow_outside_root)?;
    if !target.is_file() {
        bail!("not a file: {path}");
    }
    let meta = fs::metadata(&target)?;
    // Reject absurd binary files upfront; read bounded prefix for inspection.
    const MAX_READ_BYTES: u64 = 4 * 1024 * 1024;
    if meta.len() > MAX_READ_BYTES {
        bail!(
            "file is {} bytes (limit {} bytes); use grep_files or run_python",
            meta.len(),
            MAX_READ_BYTES
        );
    }
    let bytes = fs::read(&target)?;
    if bytes.iter().take(4096).any(|&b| b == 0) {
        bail!("file appears to be binary ({} bytes): {path}", bytes.len());
    }
    let text = String::from_utf8_lossy(&bytes);
    let start = offset_line.saturating_sub(1);
    let limit = if limit_lines == 0 {
        200
    } else {
        limit_lines.min(1000)
    };

    let lines: Vec<&str> = text.lines().collect();
    if start >= lines.len() {
        return Ok(format!(
            "(offset line {offset_line} is beyond EOF; file has {} lines)",
            lines.len()
        ));
    }
    let end = (start + limit).min(lines.len());
    let mut out = String::new();
    for (idx, line) in lines[start..end].iter().enumerate() {
        out.push_str(&format!("{:>5}: {line}\n", start + idx + 1));
    }
    if end < lines.len() {
        out.push_str(&format!(
            "... [showing lines {}-{end} of {}]\n",
            start + 1,
            lines.len()
        ));
    }
    Ok(truncate_output(&out, max_bytes, None))
}

pub fn grep_files(
    root: &Path,
    pattern: &str,
    subpath: Option<&str>,
    case_insensitive: bool,
    max_matches: usize,
    max_bytes: usize,
    allow_outside_root: bool,
) -> Result<String> {
    if pattern.trim().is_empty() {
        bail!("grep pattern must not be empty");
    }
    let target = resolve_path(root, subpath.unwrap_or("."), true, allow_outside_root)?;
    let canon_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(case_insensitive)
        .build(pattern)
        .with_context(|| format!("invalid regex pattern: {pattern}"))?;
    let mut searcher = SearcherBuilder::new()
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .line_number(true)
        .build();

    let limit = max_matches.clamp(1, 500);
    let mut hits = Vec::new();
    let mut capped = false;

    let mut search_one = |file_path: &Path| -> bool {
        if capped {
            return true;
        }
        let rel = file_path
            .strip_prefix(&canon_root)
            .unwrap_or(file_path)
            .to_string_lossy()
            .replace('\\', "/");
        let _ = searcher.search_path(
            &matcher,
            file_path,
            UTF8(|line_no, line| {
                let clean = line.trim_end_matches(['\r', '\n']);
                hits.push(format!("{rel}:{line_no}: {clean}"));
                if hits.len() >= limit {
                    capped = true;
                    return Ok(false);
                }
                Ok(true)
            }),
        );
        capped
    };

    if target.is_file() {
        search_one(&target);
    } else {
        let walker = WalkBuilder::new(&target)
            .hidden(false)
            .git_ignore(true)
            .git_global(false)
            .git_exclude(true)
            .build();
        for result in walker {
            let Ok(entry) = result else {
                continue;
            };
            if entry.file_type().is_some_and(|ft| ft.is_file()) && search_one(entry.path()) {
                break;
            }
        }
    }

    if hits.is_empty() {
        return Ok("No matches found.".into());
    }
    let mut out = hits.join("\n");
    if capped {
        out.push_str(&format!("\n... [stopped at {limit} matches]"));
    }
    Ok(truncate_output(&out, max_bytes, None))
}

pub fn write_file(
    root: &Path,
    path: &str,
    content: &str,
    allow_outside_root: bool,
) -> Result<String> {
    let target = resolve_path(root, path, false, allow_outside_root)?;
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    fs::write(&target, content).with_context(|| format!("failed to write {}", target.display()))?;
    Ok(format!("Wrote {} bytes to {path}", content.len()))
}

pub fn edit_file(
    root: &Path,
    path: &str,
    target_text: &str,
    replacement: &str,
    allow_outside_root: bool,
) -> Result<String> {
    if target_text.is_empty() {
        bail!("target must not be empty");
    }
    let target = resolve_path(root, path, true, allow_outside_root)?;
    let existing = fs::read_to_string(&target)
        .with_context(|| format!("failed to read text file {}", target.display()))?;
    let count = existing.matches(target_text).count();
    if count == 0 {
        return Err(anyhow!("target text not found in {path}"));
    }
    let updated = existing.replacen(target_text, replacement, 1);
    fs::write(&target, &updated)
        .with_context(|| format!("failed to write {}", target.display()))?;
    Ok(format!(
        "Replaced first occurrence in {path} (matched {count}x; file now {} bytes)",
        updated.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_path_traversal_unless_explicitly_allowed() {
        let parent = tempfile::tempdir().unwrap();
        let ws = parent.path().join("ws");
        let outside = parent.path().join("outside.txt");
        fs::create_dir_all(&ws).unwrap();
        fs::write(&outside, "external").unwrap();

        assert!(safe_resolve(&ws, "../outside.txt", false).is_err());
        assert!(safe_resolve(&ws, "../../Windows/System32", false).is_err());
        assert!(outside_workspace_path(&ws, "../outside.txt").is_some());
        assert!(outside_workspace_path(&ws, &outside.to_string_lossy()).is_some());
        assert!(outside_workspace_path(&ws, "sub/file.txt").is_none());

        let allowed = resolve_path(&ws, "../outside.txt", true, true).unwrap();
        assert_eq!(allowed, outside.canonicalize().unwrap());
        let read = read_file_lines(&ws, "../outside.txt", 1, 10, 4096, true).unwrap();
        assert!(read.contains("external"));

        let ok = safe_resolve(&ws, "sub/file.txt", false).unwrap();
        assert!(ok.starts_with(ws.canonicalize().unwrap()));
    }

    #[test]
    fn grep_respects_gitignore_and_finds_matches() {
        let dir = tempfile::tempdir().unwrap();
        // Initialize a minimal .git marker so `ignore` applies `.gitignore`.
        fs::create_dir_all(dir.path().join(".git")).unwrap();
        fs::write(dir.path().join(".gitignore"), "ignored.txt\n").unwrap();
        fs::write(
            dir.path().join("main.rs"),
            "fn main() {\n    println!(\"hi\");\n}\n",
        )
        .unwrap();
        fs::write(dir.path().join("ignored.txt"), "fn main() hidden\n").unwrap();

        let res = grep_files(dir.path(), "fn main", None, false, 50, 4096, false).unwrap();
        assert!(res.contains("main.rs:1: fn main()"));
        assert!(!res.contains("ignored.txt"));

        let listed = list_files(dir.path(), None, 50, false).unwrap();
        assert!(listed.contains("main.rs"));
        assert!(!listed.contains("ignored.txt"));
    }

    #[test]
    fn read_write_and_edit_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        write_file(
            dir.path(),
            "notes/a.txt",
            "line1\nhello world\nline3\n",
            false,
        )
        .unwrap();
        edit_file(
            dir.path(),
            "notes/a.txt",
            "hello world",
            "hello nyarness",
            false,
        )
        .unwrap();
        let read = read_file_lines(dir.path(), "notes/a.txt", 1, 10, 4096, false).unwrap();
        assert!(read.contains("2: hello nyarness"));
        assert!(edit_file(dir.path(), "notes/a.txt", "missing", "x", false).is_err());
    }
}
