// SPDX-License-Identifier: GPL-3.0-or-later
//! What the documentation says about the tests is true.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn sources(directory: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for path in entries.map(|entry| entry.unwrap().path()) {
        if path.is_dir() {
            sources(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs" || e == "py") {
            found.push(path);
        }
    }
}

/// `docs/testing.md` names tests, and none that does not exist.
#[test]
fn every_test_the_documentation_names_exists() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for directory in ["src", "tests", "python/tests"] {
        sources(&root.join(directory), &mut files);
    }
    let mut defined = BTreeSet::new();
    for file in files {
        for line in std::fs::read_to_string(file).unwrap().lines() {
            let line = line.trim_start().trim_start_matches("pub ");
            for keyword in ["fn ", "def "] {
                if let Some(rest) = line.strip_prefix(keyword) {
                    let name = rest
                        .split(|c: char| !c.is_alphanumeric() && c != '_')
                        .next();
                    defined.insert(name.unwrap().to_owned());
                }
            }
        }
    }
    let text = std::fs::read_to_string(root.join("docs/testing.md")).unwrap();
    let mut named = 0;
    // The modules named after this heading are no tests.
    let text = text.split("## Proofs").next().unwrap();
    let rows = text
        .lines()
        .filter(|line| line.starts_with("| ") || line.starts_with("- `"));
    for word in rows.flat_map(|line| line.split('`').skip(1).step_by(2)) {
        assert!(
            defined.contains(word),
            "docs/testing.md names no test: {word}"
        );
        named += 1;
    }
    assert!(named > 100, "only {named} names were read");
}
