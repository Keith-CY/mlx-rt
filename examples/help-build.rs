//! The build script of the example programs that take flags: what each prints for `--help`.
//!
//! A program's flags are described in the comment at the top of its source (`src/main.rs`, or
//! `src/bin/<name>.rs`), whose usage block (the lines between ```` ```text ```` and ```` ``` ````)
//! names every flag. For each such file this writes to `$OUT_DIR/help/<main or name>.txt` that
//! comment without its comment marks, its fences and the targets of its links, and to
//! `<main or name>.flags` the flags of the usage block, one a line. A flag the code names (a string
//! that is a flag alone, such as `"--model"`) and the usage block does not stops the build: the
//! help a program prints names all it takes, but `--help`.
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("help");
    fs::create_dir_all(&out).unwrap();
    println!("cargo:rerun-if-changed=src");
    let mut files = vec![(String::from("main"), PathBuf::from("src/main.rs"))];
    if let Ok(dir) = fs::read_dir("src/bin") {
        for entry in dir {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "rs") {
                let name = path.file_stem().unwrap().to_string_lossy().into_owned();
                files.push((name, path));
            }
        }
    }
    for (name, path) in files.into_iter().filter(|(_, path)| path.exists()) {
        let (help, flags) = help(&path);
        fs::write(out.join(format!("{name}.txt")), help).unwrap();
        fs::write(out.join(format!("{name}.flags")), flags.join("\n")).unwrap();
    }
}

/// The help of the program in `path` and the flags of its usage block.
fn help(path: &Path) -> (String, Vec<String>) {
    let source = fs::read_to_string(path).unwrap();
    let comment: Vec<&str> = source
        .lines()
        .take_while(|line| line.starts_with("//!"))
        .map(|line| line.strip_prefix("//! ").unwrap_or(&line[3..]))
        .collect();
    let (mut text, mut flags, mut usage) = (String::new(), Vec::new(), false);
    for line in comment {
        match line.trim() {
            "```text" => usage = true,
            "```" => usage = false,
            _ if usage => {
                flags.extend(named(line, false));
                text.push_str(line);
                text.push('\n');
            }
            _ => {
                text.push_str(&plain(line));
                text.push('\n');
            }
        }
    }
    let code: String =
        source.lines().filter(|line| !line.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    // `--help` itself every program takes
    let missing: Vec<String> =
        named(&code, true).into_iter().filter(|flag| flag != "--help" && !flags.contains(flag)).collect();
    assert!(
        missing.is_empty(),
        "{}: the code takes {missing:?}, which the usage block at the top of the file does not name",
        path.display()
    );
    flags.sort();
    flags.dedup();
    (text, flags)
}

/// The flags named in `text`: `--` and a lowercase letter or digit, then those and `-`. With
/// `quoted`, only those that are a whole string, `"--name"`.
fn named(text: &str, quoted: bool) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut flags = Vec::new();
    let mut at = 0;
    while let Some(found) = text[at..].find("--") {
        let start = at + found;
        let mut end = start + 2;
        while end < bytes.len()
            && (bytes[end].is_ascii_lowercase() || bytes[end].is_ascii_digit() || bytes[end] == b'-')
        {
            end += 1;
        }
        let begins = start + 2 < end && bytes[start + 2] != b'-';
        let whole = !quoted || (start > 0 && bytes[start - 1] == b'"' && bytes.get(end) == Some(&b'"'));
        let alone = start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'-');
        if begins && whole && alone {
            flags.push(text[start..end].to_string());
        }
        at = end.max(start + 2);
    }
    flags
}

/// `line` with each link given as its text: `[text](target)`, and `` [`name`] ``, an item of the
/// code, as `` `name` ``.
fn plain(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(open) = rest.find('[') {
        let Some(close) = rest[open..].find(']').map(|at| open + at) else { break };
        let (text, after) = (&rest[open + 1..close], &rest[close + 1..]);
        let target = after.strip_prefix('(').and_then(|t| t.find(')').filter(|&end| !t[..end].contains(' ')));
        out.push_str(&rest[..open]);
        match target {
            Some(end) => {
                out.push_str(text);
                rest = &after[end + 2..];
            }
            None if text.len() > 1 && text.starts_with('`') && text.ends_with('`') => {
                out.push_str(text);
                rest = after;
            }
            None => {
                out.push_str(&rest[open..=close]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}
