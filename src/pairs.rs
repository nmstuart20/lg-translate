//! The set of translation directions this build knows how to fetch and run.
//!
//! Candle only ships hardcoded `marian::Config` constructors for a handful of
//! OPUS-MT pairs, and none for most of the ones here. `marian::Config` derives
//! `serde::Deserialize` though, so we download each model's `config.json`
//! instead of hardcoding anything -- adding a pair is then a table entry.

// Builds without the `download` feature still list and load pairs, but never
// read the Hub-side half of the table.
#![cfg_attr(not(feature = "download"), allow(dead_code))]

use crate::input::Script;

/// Local file names inside `model/<pair-id>/`.
pub const CONFIG_FILE: &str = "config.json";
pub const SOURCE_TOKENIZER_FILE: &str = "tokenizer-source.json";
pub const TARGET_TOKENIZER_FILE: &str = "tokenizer-target.json";

/// The only weight format loaded at runtime; Candle memory-maps it.
pub const WEIGHTS_FILE: &str = "model.safetensors";

/// Fallback when a repo never got a safetensors conversion. These files are
/// converted to [`WEIGHTS_FILE`] during setup rather than loaded directly:
/// the Helsinki-NLP checkpoints predate PyTorch 1.6 and are raw pickle streams,
/// not the ZIP container Candle's `from_pth` reads.
pub const PYTORCH_WEIGHTS_FILE: &str = "pytorch_model.bin";

/// Files the local tokenizer conversion needs, copied verbatim from the Hub.
pub const SPM_FILES: [&str; 4] = [
    "source.spm",
    "target.spm",
    "vocab.json",
    "tokenizer_config.json",
];

pub enum TokenizerSource {
    /// Someone already published converted `tokenizer.json` files on the Hub.
    Prebuilt {
        repo: &'static str,
        source: &'static str,
        target: &'static str,
    },
    /// Upstream only ships `source.spm`/`target.spm`/`vocab.json`, so the
    /// tokenizers have to be converted locally once (see `tools/`).
    Convert,
}

pub struct PairSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub model_repo: &'static str,
    pub model_revision: Option<&'static str>,
    pub tokenizer: TokenizerSource,
    pub script: Script,
}

/// The order the selection prompt and `/help` list them in.
static PAIRS: &[PairSpec] = &[
    PairSpec {
        id: "en-es",
        label: "English -> Spanish",
        model_repo: "Helsinki-NLP/opus-mt-en-es",
        model_revision: Some("refs/pr/4"),
        tokenizer: TokenizerSource::Prebuilt {
            repo: "KeighBee/candle-marian",
            source: "tokenizer-marian-base-en-es-en.json",
            target: "tokenizer-marian-base-en-es-es.json",
        },
        script: Script::Latin,
    },
    PairSpec {
        id: "de-en",
        label: "German -> English",
        model_repo: "Helsinki-NLP/opus-mt-de-en",
        model_revision: None,
        tokenizer: TokenizerSource::Convert,
        script: Script::Latin,
    },
    PairSpec {
        id: "el-en",
        label: "Greek -> English",
        model_repo: "Helsinki-NLP/opus-mt-grk-en",
        model_revision: None,
        tokenizer: TokenizerSource::Convert,
        script: Script::Greek,
    },
    PairSpec {
        id: "es-en",
        label: "Spanish -> English",
        model_repo: "Helsinki-NLP/opus-mt-es-en",
        model_revision: None,
        tokenizer: TokenizerSource::Convert,
        script: Script::Latin,
    },
    PairSpec {
        id: "ru-en",
        label: "Russian -> English",
        model_repo: "Helsinki-NLP/opus-mt-ru-en",
        model_revision: None,
        tokenizer: TokenizerSource::Convert,
        script: Script::Cyrillic,
    },
    PairSpec {
        id: "sv-en",
        label: "Swedish -> English",
        model_repo: "Helsinki-NLP/opus-mt-sv-en",
        model_revision: None,
        tokenizer: TokenizerSource::Convert,
        script: Script::Latin,
    },
];

pub fn all() -> &'static [PairSpec] {
    PAIRS
}

pub fn find(id: &str) -> Option<&'static PairSpec> {
    PAIRS.iter().find(|p| p.id.eq_ignore_ascii_case(id))
}

/// Every known id, for the messages that have to name them all.
pub fn ids() -> Vec<&'static str> {
    PAIRS.iter().map(|p| p.id).collect()
}

/// One file of the screenshot OCR models (see `src/ocr/`). Each is plain
/// ONNX, fetched as is (no conversion) and pinned to a revision and a hash,
/// so an upstream change can never swap in a model the compiled-in character
/// sets don't match.
pub struct OcrAsset {
    /// Local name inside `model/ocr/`.
    pub file: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    /// Path inside the repo.
    pub remote_path: &'static str,
    /// Lowercase hex SHA-256 of the file.
    pub sha256: &'static str,
}

static OCR_ASSETS: &[OcrAsset] = &[
    OcrAsset {
        file: crate::ocr::DET_FILE,
        repo: "deepghs/paddleocr",
        revision: "e7bd63d9c674c96bd4fdab435af0efb383919c18",
        remote_path: "det/en_PP-OCRv3_det/model.onnx",
        sha256: "69d10a2f151e0561e7e6c948ff0207a5fb84789fa6a4591d1d08138e3d82f1f9",
    },
    OcrAsset {
        file: crate::ocr::LATIN_REC_FILE,
        repo: "PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx",
        revision: "89d3a50e2c27e2e7cceeab0e944c25c807d5db4f",
        remote_path: "inference.onnx",
        sha256: "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498",
    },
    OcrAsset {
        file: crate::ocr::CYRILLIC_REC_FILE,
        repo: "PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx",
        revision: "9a32171fc5718746875e1a261818884517975013",
        remote_path: "inference.onnx",
        sha256: "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd",
    },
];

pub fn ocr_assets() -> &'static [OcrAsset] {
    OCR_ASSETS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_assets_are_pinned() {
        for asset in ocr_assets() {
            assert_eq!(asset.revision.len(), 40, "{}: pin a commit", asset.file);
            assert_eq!(asset.sha256.len(), 64, "{}", asset.file);
            assert!(
                asset
                    .sha256
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "{}: sha256 must be lowercase hex",
                asset.file
            );
        }
        let files: std::collections::HashSet<_> = ocr_assets().iter().map(|a| a.file).collect();
        assert_eq!(files.len(), ocr_assets().len(), "duplicate local file name");
    }
}
