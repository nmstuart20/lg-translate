//! One-time setup: fetch each pair's weights, config and tokenizers, and the
//! screenshot OCR models.
//!
//! The fetching half needs the `download` cargo feature (on by default).
//! Legacy Windows packages are built without it: their models are downloaded
//! and converted on a modern machine and copied across, so only
//! [`is_ready`] is compiled in.

use std::path::Path;

use crate::pairs::{self, PairSpec};

#[cfg(feature = "download")]
pub use fetch::{download, download_ocr};

/// Stand-in for builds without the `download` feature, so `--download-model`
/// explains itself instead of disappearing from the CLI.
#[cfg(not(feature = "download"))]
pub fn download(pair: &PairSpec, _model_dir: &Path) -> anyhow::Result<()> {
    anyhow::bail!(
        "this build cannot download models (built without the `download` feature).\n\
         Run `lg-translate --download-model {}` on a machine with the standard build \
         and copy its model folder next to this executable.",
        pair.id
    )
}

/// Stand-in for [`download_ocr`] in builds without the `download` feature.
#[cfg(not(feature = "download"))]
pub fn download_ocr(_model_dir: &Path) -> anyhow::Result<()> {
    anyhow::bail!(
        "this build cannot download models (built without the `download` feature).\n\
         Run `lg-translate --download-model ocr` on a machine with the standard build \
         and copy its model\\{} folder next to this executable.",
        crate::ocr::MODEL_DIR
    )
}

/// Whether every screenshot OCR model is in `model/ocr/`. Presence only:
/// hashes are checked when downloading, and a partial download never gets
/// the final name.
pub fn ocr_ready(model_dir: &Path) -> bool {
    let dir = model_dir.join(crate::ocr::MODEL_DIR);
    pairs::ocr_assets()
        .iter()
        .all(|asset| dir.join(asset.file).exists())
}

/// Whether everything needed to load `pair` is already on disk.
pub fn is_ready(pair: &PairSpec, model_dir: &Path) -> bool {
    let pair_dir = model_dir.join(pair.id);

    pair_dir.join(pairs::WEIGHTS_FILE).exists()
        && pair_dir.join(pairs::CONFIG_FILE).exists()
        && pair_dir.join(pairs::SOURCE_TOKENIZER_FILE).exists()
        && pair_dir.join(pairs::TARGET_TOKENIZER_FILE).exists()
}

#[cfg(feature = "download")]
mod fetch {
    use anyhow::{bail, Context, Result};
    use std::{
        fs,
        io::{self, Read, Write},
        path::{Path, PathBuf},
        process::Command,
    };

    use sha2::{Digest, Sha256};

    use crate::pairs::{self, PairSpec, TokenizerSource};

    /// The converter is embedded so a copied-around executable can still set up a
    /// new pair without the source tree next to it.
    const CONVERTER: &str = include_str!("../tools/convert_model.py");
    const CONVERTER_NAME: &str = "convert_model.py";

    const HUB_ENDPOINT: &str = "https://huggingface.co";

    /// Everything needed to build the download URL for one of its files.
    struct Repo {
        id: &'static str,
        revision: &'static str,
    }

    impl Repo {
        fn new(id: &'static str, revision: Option<&'static str>) -> Self {
            Repo {
                id,
                revision: revision.unwrap_or("main"),
            }
        }

        fn pinned(id: &'static str, revision: &'static str) -> Self {
            Repo { id, revision }
        }

        fn url(&self, file: &str) -> String {
            // A revision is one path segment, so the slashes in the likes of
            // `refs/pr/4` have to be escaped rather than passed through.
            let revision = self.revision.replace('/', "%2F");
            format!("{HUB_ENDPOINT}/{}/resolve/{revision}/{file}", self.id)
        }
    }

    pub fn download(pair: &PairSpec, model_dir: &Path) -> Result<()> {
        let pair_dir = model_dir.join(pair.id);
        fs::create_dir_all(&pair_dir)?;

        println!("Downloading {} ({})...", pair.label, pair.model_repo);
        println!("Destination: {}", pair_dir.display());

        let model_repo = Repo::new(pair.model_repo, pair.model_revision);

        fetch(&model_repo, pairs::CONFIG_FILE, &pair_dir)?;

        // Several OPUS-MT repos only ever published the PyTorch pickle, which has
        // to be converted below before it can be loaded.
        let mut needs_conversion = false;
        if fetch(&model_repo, pairs::WEIGHTS_FILE, &pair_dir).is_err() {
            fetch(&model_repo, pairs::PYTORCH_WEIGHTS_FILE, &pair_dir).with_context(|| {
                format!(
                    "{} has neither {} nor {}",
                    pair.model_repo,
                    pairs::WEIGHTS_FILE,
                    pairs::PYTORCH_WEIGHTS_FILE
                )
            })?;
            needs_conversion = true;
        }

        match pair.tokenizer {
            TokenizerSource::Prebuilt {
                repo,
                source,
                target,
            } => {
                let tokenizer_repo = Repo::new(repo, None);
                fetch_as(
                    &tokenizer_repo,
                    source,
                    &pair_dir,
                    pairs::SOURCE_TOKENIZER_FILE,
                )?;
                fetch_as(
                    &tokenizer_repo,
                    target,
                    &pair_dir,
                    pairs::TARGET_TOKENIZER_FILE,
                )?;
            }
            TokenizerSource::Convert => {
                for name in pairs::SPM_FILES {
                    fetch(&model_repo, name, &pair_dir)?;
                }
                needs_conversion = true;
            }
        }

        if needs_conversion {
            convert(&pair_dir)?;
        }

        println!("{} ready.\n", pair.label);
        Ok(())
    }

    /// Fetch the screenshot OCR models into `model/ocr/`, checking each
    /// against its pinned SHA-256. Files already there that match are kept,
    /// so a rerun only fetches what is missing or damaged.
    pub fn download_ocr(model_dir: &Path) -> Result<()> {
        let dir = model_dir.join(crate::ocr::MODEL_DIR);
        fs::create_dir_all(&dir)?;

        println!("Downloading screenshot OCR models...");
        println!("Destination: {}", dir.display());

        for asset in pairs::ocr_assets() {
            let destination = dir.join(asset.file);
            if destination.exists() {
                match sha256_file(&destination) {
                    Ok(hash) if hash == asset.sha256 => {
                        println!("  {} (already downloaded)", destination.display());
                        continue;
                    }
                    Ok(_) => println!("  {} does not match; downloading again", asset.file),
                    Err(err) => println!(
                        "  could not read {} ({err}); downloading again",
                        destination.display()
                    ),
                }
                // Remove it first: if the new download fails, a damaged file
                // must not stay behind for `ocr_ready` to count.
                fs::remove_file(&destination)
                    .with_context(|| format!("failed to remove {}", destination.display()))?;
            }

            let repo = Repo::pinned(asset.repo, asset.revision);
            fetch_checked(
                &repo,
                asset.remote_path,
                &dir,
                asset.file,
                Some(asset.sha256),
            )?;
        }

        println!("Screenshot OCR ready.\n");
        Ok(())
    }

    fn sha256_file(path: &Path) -> io::Result<String> {
        let mut hasher = Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hasher)?;
        Ok(hex(&hasher.finalize()))
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Passes writes through to `inner`, hashing them when `hasher` is set
    /// (only pinned downloads have a hash to check).
    struct HashingWriter<W> {
        inner: W,
        hasher: Option<Sha256>,
    }

    impl<W: Write> Write for HashingWriter<W> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let written = self.inner.write(buf)?;
            if let Some(hasher) = &mut self.hasher {
                hasher.update(&buf[..written]);
            }
            Ok(written)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    fn fetch(repo: &Repo, name: &str, pair_dir: &Path) -> Result<PathBuf> {
        fetch_as(repo, name, pair_dir, name)
    }

    fn fetch_as(repo: &Repo, remote_name: &str, dir: &Path, local_name: &str) -> Result<PathBuf> {
        fetch_checked(repo, remote_name, dir, local_name, None)
    }

    /// Download `remote_name` from `repo` to `dir/local_name`. With
    /// `expected_sha256`, a file whose hash differs is discarded and reported
    /// instead of being kept.
    fn fetch_checked(
        repo: &Repo,
        remote_name: &str,
        dir: &Path,
        local_name: &str,
        expected_sha256: Option<&str>,
    ) -> Result<PathBuf> {
        let url = repo.url(remote_name);
        let mut response = ureq::get(&url)
            .call()
            .with_context(|| format!("failed to download {url}"))?;

        let total = response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok());

        // Download alongside the destination and rename once complete, so an
        // interrupted setup cannot leave a truncated file that `is_ready` accepts.
        let destination = dir.join(local_name);
        let partial = dir.join(format!("{local_name}.part"));
        let file = fs::File::create(&partial)
            .with_context(|| format!("failed to create {}", partial.display()))?;
        let mut sink = HashingWriter {
            inner: file,
            hasher: expected_sha256.map(|_| Sha256::new()),
        };

        copy_with_progress(
            response.body_mut().as_reader(),
            &mut sink,
            local_name,
            total,
        )
        .with_context(|| format!("failed while downloading {url}"))?;
        let HashingWriter {
            inner: file,
            hasher,
        } = sink;
        drop(file);

        if let (Some(expected), Some(hasher)) = (expected_sha256, hasher) {
            let actual = hex(&hasher.finalize());
            if actual != expected {
                let _ = fs::remove_file(&partial);
                bail!(
                    "{url} has the wrong checksum\n  expected sha256 {expected}\n  got      sha256 {actual}"
                );
            }
        }

        fs::rename(&partial, &destination)
            .with_context(|| format!("failed to write {}", destination.display()))?;

        println!("  {}", destination.display());
        Ok(destination)
    }

    fn copy_with_progress(
        mut reader: impl Read,
        mut sink: impl Write,
        label: &str,
        total: Option<u64>,
    ) -> io::Result<()> {
        let mut buffer = vec![0u8; 64 * 1024];
        let mut done: u64 = 0;
        let mut drawn: u64 = 0;

        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            sink.write_all(&buffer[..read])?;
            done += read as u64;

            // Redraw once per megabyte for the progress reporting
            if done - drawn >= 1 << 20 {
                drawn = done;
                match total {
                    Some(total) if total > 0 => print!(
                        "\r  {label}  {} / {} ({}%)",
                        megabytes(done),
                        megabytes(total),
                        done * 100 / total
                    ),
                    _ => print!("\r  {label}  {}", megabytes(done)),
                }
                let _ = io::stdout().flush();
            }
        }

        sink.flush()?;
        if drawn > 0 {
            // Clear the progress line so the final path below replaces it.
            // crossterm, not raw ANSI, so old Windows consoles cope too.
            // Cosmetic only: with no console attached it can fail, and that
            // must not fail a download whose bytes are already on disk.
            let _ = crossterm::execute!(
                io::stdout(),
                crossterm::cursor::MoveToColumn(0),
                crossterm::terminal::Clear(crossterm::terminal::ClearType::CurrentLine)
            );
        }
        Ok(())
    }

    fn megabytes(bytes: u64) -> String {
        format!("{:.1} MB", bytes as f64 / 1_000_000.0)
    }

    /// Run the bundled converter, which re-saves legacy PyTorch weights as
    /// safetensors and turns `.spm` files into `tokenizer.json`.
    fn convert(pair_dir: &Path) -> Result<()> {
        let script = pair_dir.join(CONVERTER_NAME);
        fs::write(&script, CONVERTER)
            .with_context(|| format!("failed to write {}", script.display()))?;

        println!("Preparing model files (needs Python)...");

        for interpreter in ["python3", "python"] {
            match Command::new(interpreter)
                .arg(&script)
                .arg(pair_dir)
                .status()
            {
                Ok(status) if status.success() => return Ok(()),
                // Ran, but failed -- usually missing transformers. Report rather
                // than silently trying the next interpreter name.
                Ok(_) => break,
                // Interpreter not on PATH; try the next name.
                Err(_) => continue,
            }
        }

        bail!(
            "could not prepare the model files automatically.\n\n\
         Install the dependencies and run the bundled script by hand:\n\
         \x20   pip install \"transformers[sentencepiece]\" protobuf\n\
         \x20   pip install torch --index-url https://download.pytorch.org/whl/cpu\n\
         \x20   python {} {}\n\n\
         ",
            script.display(),
            pair_dir.display(),
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn hashing_writer_matches_sha256() {
            let mut sink = HashingWriter {
                inner: Vec::new(),
                hasher: Some(Sha256::new()),
            };
            copy_with_progress(&b"abc"[..], &mut sink, "test", Some(3)).unwrap();
            assert_eq!(sink.inner, b"abc");
            assert_eq!(
                hex(&sink.hasher.unwrap().finalize()),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
        }
    }
}
