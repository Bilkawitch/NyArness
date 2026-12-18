//! Agent Skills (`agentskills.io` `SKILL.md`) loader implementing 3-level progressive
//! disclosure with `yaml-rust2` (avoiding archived `serde_yaml` / `yaml-rust`).

use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use yaml_rust2::{Yaml, YamlLoader};

#[derive(Debug, Clone)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub compatibility: Option<String>,
    pub skill_dir: PathBuf,
    pub skill_file: PathBuf,
    pub enabled: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    pub skills: Vec<SkillEntry>,
}

impl SkillCatalog {
    /// Scans each root directory for `<root>/*/SKILL.md` (and `<root>/SKILL.md`).
    pub fn scan_roots(roots: &[PathBuf]) -> Self {
        let mut by_name: BTreeMap<String, SkillEntry> = BTreeMap::new();
        for root in roots {
            if !root.is_dir() {
                continue;
            }
            let direct = root.join("SKILL.md");
            if direct.is_file()
                && let Ok(entry) = parse_skill_entry(&direct)
            {
                by_name.entry(entry.name.clone()).or_insert(entry);
            }
            let Ok(read_dir) = fs::read_dir(root) else {
                continue;
            };
            for item in read_dir.flatten() {
                let path = item.path();
                if !path.is_dir() {
                    continue;
                }
                let skill_file = path.join("SKILL.md");
                if skill_file.is_file()
                    && let Ok(entry) = parse_skill_entry(&skill_file)
                {
                    by_name.entry(entry.name.clone()).or_insert(entry);
                }
            }
        }
        Self {
            skills: by_name.into_values().collect(),
        }
    }

    pub fn has_enabled(&self) -> bool {
        self.skills.iter().any(|s| s.enabled)
    }

    /// Level 1 metadata manifest placed in the static system prompt (~tens of tokens per skill).
    pub fn prompt_manifest(&self) -> Option<String> {
        let enabled: Vec<&SkillEntry> = self.skills.iter().filter(|s| s.enabled).collect();
        if enabled.is_empty() {
            return None;
        }
        let mut out = String::from(
            "Available Agent Skills (call `load_skill` with the exact name before using one):\n",
        );
        for skill in enabled {
            out.push_str(&format!("- {}: {}\n", skill.name, skill.description));
        }
        Some(out)
    }

    /// Level 2 activation: loads the full Markdown instructions body on demand.
    pub fn load_body(&self, name: &str) -> Result<String> {
        let entry = self
            .skills
            .iter()
            .find(|s| s.enabled && s.name == name)
            .ok_or_else(|| anyhow::anyhow!("skill not found or disabled: {name}"))?;
        let raw = fs::read_to_string(&entry.skill_file)?;
        let (_, body) = split_frontmatter(&raw)?;
        Ok(format!(
            "# Skill: {}\nBase directory: {}\n\n{}",
            entry.name,
            entry.skill_dir.display(),
            body.trim()
        ))
    }
}

fn split_frontmatter(raw: &str) -> Result<(&str, &str)> {
    let content = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let Some(after_open) = content
        .strip_prefix("---\r\n")
        .or_else(|| content.strip_prefix("---\n"))
    else {
        bail!("SKILL.md missing opening YAML frontmatter delimiter `---`");
    };
    let (pos, delim_len) = if let Some(p) = after_open.find("\r\n---") {
        (p, 5)
    } else if let Some(p) = after_open.find("\n---") {
        (p, 4)
    } else {
        bail!("SKILL.md missing closing YAML frontmatter delimiter `---`");
    };
    let yaml = &after_open[..pos];
    let rest = &after_open[pos + delim_len..];
    let body = rest
        .strip_prefix("\r\n")
        .or_else(|| rest.strip_prefix('\n'))
        .unwrap_or(rest);
    Ok((yaml, body))
}

fn is_valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('-')
        && !name.ends_with('-')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn yaml_string(doc: &Yaml, key: &str) -> Option<String> {
    doc[key]
        .as_str()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

pub fn parse_skill_entry(skill_file: &Path) -> Result<SkillEntry> {
    let raw = fs::read_to_string(skill_file)?;
    let (yaml_src, _) = split_frontmatter(&raw)?;
    let docs = YamlLoader::load_from_str(yaml_src)?;
    let Some(doc) = docs.first() else {
        bail!("empty YAML frontmatter in {}", skill_file.display());
    };
    let name = yaml_string(doc, "name").ok_or_else(|| anyhow::anyhow!("missing `name`"))?;
    if !is_valid_skill_name(&name) {
        bail!("invalid skill name `{name}` (expected lowercase a-z, 0-9, '-')");
    }
    let description =
        yaml_string(doc, "description").ok_or_else(|| anyhow::anyhow!("missing `description`"))?;
    let description: String = description.chars().take(1024).collect();
    let skill_dir = skill_file
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    Ok(SkillEntry {
        name,
        description,
        license: yaml_string(doc, "license"),
        compatibility: yaml_string(doc, "compatibility"),
        skill_dir,
        skill_file: skill_file.to_path_buf(),
        enabled: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_skill_and_supports_progressive_disclosure() {
        let dir = tempfile::tempdir().unwrap();
        let skill_dir = dir.path().join("pdf-helper");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: pdf-helper\ndescription: Extract text from PDF files.\nlicense: MIT\n---\n\n# Steps\nUse python -I.\n",
        )
        .unwrap();
        let bad_dir = dir.path().join("BadName");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(
            bad_dir.join("SKILL.md"),
            "---\nname: Invalid_Name\ndescription: Should be skipped.\n---\nBody\n",
        )
        .unwrap();

        let catalog = SkillCatalog::scan_roots(&[dir.path().to_path_buf()]);
        assert_eq!(catalog.skills.len(), 1);
        let manifest = catalog.prompt_manifest().unwrap();
        assert!(manifest.contains("pdf-helper: Extract text from PDF files."));
        assert!(!manifest.contains("Use python -I."));

        let body = catalog.load_body("pdf-helper").unwrap();
        assert!(body.contains("Use python -I."));
        assert!(body.contains("Base directory:"));
    }
}
