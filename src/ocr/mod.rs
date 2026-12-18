//! Offline screenshot OCR: PaddleOCR models run through tract (the PP-OCRv3
//! text detector and the PP-OCRv5 mobile recognizers).
//!
//! Pure Rust end to end, because nothing else reads images on Windows XP:
//! Windows' own OCR needs Windows 10 and ONNX Runtime does not load on XP.
//!
//! [`Ocr::read`] finds text lines in an image: [`detect`] locates them and
//! [`recognize`] reads each one ([`cyrillic`] untangles Latin and Cyrillic
//! look-alikes the Cyrillic model mixes within a word). [`layout`] then groups the lines into the blocks that
//! get translated together.

// The screenshot pipeline that calls this lands in the next phase; until then
// only the tests use it.
#![allow(dead_code)]

pub mod cyrillic;
pub mod detect;
pub mod layout;
pub mod recognize;

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::RgbImage;

use crate::input::Script;

/// The OCR models' directory inside the model directory.
pub const MODEL_DIR: &str = "ocr";

/// Files inside [`MODEL_DIR`].
pub const DET_FILE: &str = "det.onnx";
/// `latin_PP-OCRv5_mobile_rec`: German, Spanish, Swedish and other Latin text.
pub const LATIN_REC_FILE: &str = "latin_rec.onnx";
/// `eslav_PP-OCRv5_mobile_rec`: Russian, Ukrainian and Belarusian.
pub const CYRILLIC_REC_FILE: &str = "eslav_rec.onnx";

/// Each recognizer's character set, compiled in: upstream ships it only
/// inside the model's `inference.yml`, and building it in means a model can
/// never be paired with the wrong one (the class count is checked on load).
const LATIN_DICT: &str = include_str!("dict/latin.txt");
const CYRILLIC_DICT: &str = include_str!("dict/eslav.txt");

/// An axis-aligned box in source image pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// One past the last column.
    pub fn right(&self) -> u32 {
        self.x.saturating_add(self.width)
    }

    /// One past the last row.
    pub fn bottom(&self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// The part of this rect inside a `width` x `height` image.
    pub fn clip(&self, width: u32, height: u32) -> Rect {
        let x = self.x.min(width);
        let y = self.y.min(height);
        Rect::new(
            x,
            y,
            self.right().min(width) - x,
            self.bottom().min(height) - y,
        )
    }

    /// The smallest rect covering both.
    pub fn union(&self, other: &Rect) -> Rect {
        let x = self.x.min(other.x);
        let y = self.y.min(other.y);
        Rect::new(
            x,
            y,
            self.right().max(other.right()) - x,
            self.bottom().max(other.bottom()) - y,
        )
    }
}

/// One recognized line of text.
#[derive(Clone, Debug, PartialEq)]
pub struct TextLine {
    pub rect: Rect,
    pub text: String,
    /// Mean per-character confidence in `0..=1`.
    pub score: f32,
}

/// The recognizer, dictionary pair and detector for one script.
pub struct Ocr {
    script: Script,
    detector: detect::Detector,
    recognizer: recognize::Recognizer,
}

impl Ocr {
    /// Load the detector plus the recognizer for `script` from `model_dir`.
    pub fn load(model_dir: &Path, script: Script) -> Result<Self> {
        let (rec_file, dict) = recognizer_for(script)?;
        let detector = detect::Detector::load(&model_dir.join(DET_FILE))
            .context("loading the OCR text detector")?;
        let recognizer = recognize::Recognizer::load(&model_dir.join(rec_file), dict)
            .context("loading the OCR text recognizer")?;
        Ok(Self {
            script,
            detector,
            recognizer,
        })
    }

    pub fn script(&self) -> Script {
        self.script
    }

    /// Every text line found in `image`, top to bottom, left to right.
    pub fn read(&mut self, image: &RgbImage) -> Result<Vec<TextLine>> {
        let rects = self.detector.detect(image).context("detecting text")?;
        let mut lines = Vec::with_capacity(rects.len());
        for rect in rects {
            let line = self
                .recognizer
                .recognize(image, rect)
                .context("recognizing text")?;
            if let Some(mut line) = line {
                if self.script == Script::Cyrillic {
                    line.text = cyrillic::fix_homoglyphs(&line.text);
                }
                lines.push(line);
            }
        }
        layout::sort_reading_order(&mut lines);
        Ok(lines)
    }
}

/// The recognizer model file and its character set for `script`.
fn recognizer_for(script: Script) -> Result<(&'static str, &'static str)> {
    match script {
        Script::Latin => Ok((LATIN_REC_FILE, LATIN_DICT)),
        Script::Cyrillic => Ok((CYRILLIC_REC_FILE, CYRILLIC_DICT)),
        Script::Greek => bail!("screenshot OCR does not support Greek"),
    }
}

/// End-to-end runs against the real models. Ignored by default since the
/// models are a separate download: put them in `model/ocr/` (or point
/// `LG_OCR_MODEL_DIR` at them) and run `cargo test -- --ignored ocr`.
#[cfg(test)]
mod golden {
    use std::{path::PathBuf, time::Instant};

    use super::*;

    fn model_dir() -> PathBuf {
        std::env::var_os("LG_OCR_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model/ocr"))
    }

    fn fixture(name: &str) -> RgbImage {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        image::open(&path)
            .unwrap_or_else(|err| panic!("opening {}: {err}", path.display()))
            .into_rgb8()
    }

    /// Levenshtein distance in characters.
    fn edit_distance(a: &str, b: &str) -> usize {
        let b: Vec<char> = b.chars().collect();
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.chars().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            for (j, y) in b.iter().enumerate() {
                let above = row[j + 1];
                row[j + 1] = if x == *y {
                    diagonal
                } else {
                    1 + diagonal.min(above).min(row[j])
                };
                diagonal = above;
            }
        }
        row[b.len()]
    }

    /// OCR `image_name` and check every `expected` text was found, as a line
    /// or a block, with a
    /// character error rate of at most `max_cer`. A little slack rather than
    /// exact matches, so a one-letter slip on a small UI font is not a
    /// failure (the translator copes with those).
    fn assert_reads(script: Script, image_name: &str, max_cer: f32, expected: &[&str]) {
        let start = Instant::now();
        let mut ocr = Ocr::load(&model_dir(), script).expect("loading OCR models");
        let loaded = start.elapsed();
        let start = Instant::now();
        let lines = ocr.read(&fixture(image_name)).expect("running OCR");
        let read = start.elapsed();

        let blocks = layout::group_blocks(&lines);
        println!("{image_name}: load {loaded:.2?}, read {read:.2?}");
        for line in &lines {
            println!("  line {:?} {:.3} {:?}", line.rect, line.score, line.text);
        }
        for block in &blocks {
            println!("  block {:?} {:?}", block.rect, block.text);
        }

        let mut failures = Vec::new();
        for want in expected {
            // Lines too, so the check is of reading, not of how layout
            // happened to group the lines.
            let candidates = blocks
                .iter()
                .map(|b| b.text.as_str())
                .chain(lines.iter().map(|l| l.text.as_str()));
            let (best, distance) = candidates
                .map(|text| (text, edit_distance(text, want)))
                .min_by_key(|&(_, d)| d)
                .unwrap_or(("", want.chars().count()));
            let cer = distance as f32 / want.chars().count() as f32;
            println!("  CER {cer:.2} {want:?} ~ {best:?}");
            if cer > max_cer {
                failures.push(*want);
            }
        }
        assert!(failures.is_empty(), "misread blocks: {failures:?}");
    }

    #[test]
    #[ignore = "needs the OCR models"]
    fn ocr_reads_russian_dialog() {
        assert_reads(
            Script::Cyrillic,
            "ru_dialog.png",
            0.05,
            &[
                "Параметры подключения",
                "Имя пользователя:",
                "Иванов",
                "Пароль:",
                "Не удалось подключиться к серверу. Проверьте сетевое подключение и повторите попытку позже.",
                "Сохранить пароль",
                "Отмена",
                "Готово",
            ],
        );
    }

    /// Latin names, files and acronyms inside Russian lines: the recognizer
    /// mixes look-alike letters within such words, which [`cyrillic`] has
    /// to sort out. "Copy" is the known casualty: every letter of it has a
    /// Cyrillic twin, so it comes out as "Сору" (hence the looser limit).
    #[test]
    #[ignore = "needs the OCR models"]
    fn ocr_reads_latin_words_in_russian_lines() {
        assert_reads(
            Script::Cyrillic,
            "ru_mixed.png",
            0.12,
            &[
                "Нажмите Copy или Paste в меню Excel.",
                "Файл setup.exe не найден в папке C:\\Windows.",
                "Ошибка HTTP 404: страница не найдена",
                "Версия Microsoft Office 2003 SP3",
                "Сетевое окружение",
                "В корзину",
                "Справка",
            ],
        );
    }

    #[test]
    #[ignore = "needs the OCR models"]
    fn ocr_reads_german_dialog() {
        assert_reads(
            Script::Latin,
            "de_dialog.png",
            0.05,
            &[
                "Verbindungseinstellungen",
                "Benutzername:",
                "Müller",
                "Kennwort:",
                "Die Verbindung zum Server ist fehlgeschlagen. Bitte überprüfen Sie die Netzwerkverbindung und versuchen Sie es später erneut.",
                "Kennwort speichern",
                "Abbrechen",
                "Fertig",
            ],
        );
    }

    /// Print what OCR finds in any image, for trying real screenshots:
    /// `LG_OCR_IMAGE=shot.png LG_OCR_SCRIPT=cyrillic cargo test --release
    /// -- --ignored ocr_dump --nocapture`.
    #[test]
    #[ignore = "needs the OCR models and LG_OCR_IMAGE"]
    fn ocr_dump() {
        let Some(path) = std::env::var_os("LG_OCR_IMAGE") else {
            println!("set LG_OCR_IMAGE to an image to read");
            return;
        };
        let script = match std::env::var("LG_OCR_SCRIPT").as_deref() {
            Ok("cyrillic") => Script::Cyrillic,
            _ => Script::Latin,
        };
        let image = image::open(&path).expect("opening image").into_rgb8();
        let mut ocr = Ocr::load(&model_dir(), script).expect("loading OCR models");
        let start = Instant::now();
        let lines = ocr.read(&image).expect("running OCR");
        println!("read {:.2?}", start.elapsed());
        for block in layout::group_blocks(&lines) {
            for line in &block.lines {
                println!("  {:?} {:.3} {:?}", line.rect, line.score, line.text);
            }
            println!("  => {:?}", block.text);
        }
    }

    #[test]
    #[ignore = "needs the OCR models"]
    fn ocr_rejects_greek() {
        let err = Ocr::load(&model_dir(), Script::Greek)
            .err()
            .expect("Greek must fail");
        assert!(err.to_string().contains("does not support Greek"));
    }
}
