//! Screenshot translation: read the text in an image, translate it block by
//! block, and paint the translations over the original text.
//!
//! [`capture`] gets the image (clipboard or screen, Windows only; files work
//! everywhere), [`crate::ocr`] reads it, the active pair's translator
//! translates it and [`render`] paints the result, which [`save`] writes
//! beside the executable for [`open`] to show.

pub mod capture;
pub mod render;

use std::{
    collections::HashMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{bail, Context, Result};
use image::RgbImage;

use crate::{
    input::Script,
    ocr::{
        detect::MAX_IMAGE_SIDE,
        layout::{self, TextBlock},
    },
    Session,
};

/// The folder beside the executable that translated screenshots go to.
pub const OUTPUT_DIR: &str = "screenshots";

/// Load the OCR models and the translator for the active pair, so a slow
/// first load happens before a `/screen` countdown rather than after it, and
/// a pair OCR cannot read (Greek) fails before anything is captured.
pub fn prepare(session: &mut Session) -> Result<()> {
    let pair = session.active;
    session.ocr_for(pair.script)?;
    session
        .translator_for(pair)
        .with_context(|| format!("could not load {}", pair.label))?;
    Ok(())
}

/// A copy of `image` with each block of text painted over by its
/// translation into the active pair's target language.
pub fn translate_image(session: &mut Session, image: &RgbImage) -> Result<RgbImage> {
    let pair = session.active;
    let start = Instant::now();

    print!("Reading text ({}x{})...", image.width(), image.height());
    io::stdout().flush().ok();
    let lines = session.ocr_for(pair.script)?.read(image)?;
    println!(" {} lines", lines.len());

    let blocks: Vec<TextBlock> = layout::group_blocks(&lines)
        .into_iter()
        .filter(|block| worth_translating(&block.text, pair.script))
        .collect();
    if blocks.is_empty() {
        bail!("found no text to translate in the image");
    }

    let translator = session
        .translator_for(pair)
        .with_context(|| format!("could not load {}", pair.label))?;
    let texts: Vec<&str> = blocks.iter().map(|b| b.text.as_str()).collect();
    let translations = translate_all(
        &texts,
        |text| translator.translate(text),
        |done, total| {
            print!("\rTranslating {done}/{total}");
            io::stdout().flush().ok();
        },
    );
    println!();

    // LG_DEBUG_OCR=1 lists what OCR read and what it became, for checking a
    // bad result on a machine where only the console is to hand.
    if std::env::var_os("LG_DEBUG_OCR").is_some() {
        for (block, translation) in blocks.iter().zip(&translations) {
            let r = block.rect;
            println!(
                "  [{},{} {}x{}] {:?} -> {:?}",
                r.x, r.y, r.width, r.height, block.text, translation
            );
        }
    }

    let labels: Vec<render::Label> = blocks
        .iter()
        .zip(&translations)
        .filter_map(|(block, translation)| {
            Some(render::Label {
                rect: block.rect,
                text: translation.as_deref()?,
                line_height: line_height(block),
            })
        })
        .collect();

    if labels.is_empty() {
        bail!("none of the {} blocks could be translated", blocks.len());
    }

    let mut output = image.clone();
    render::paint(&mut output, &labels);
    println!(
        "Translated {} blocks in {:.1} s",
        labels.len(),
        start.elapsed().as_secs_f32()
    );
    Ok(output)
}

/// Whether `text` is worth sending to the translator. Anything skipped keeps
/// its original pixels.
///
/// - It needs two letters or more: numbers, bullets and stray OCR specks have
///   none, and a lone letter is nearly always an icon or a window button read
///   as one ("х" for a close box).
/// - From a Cyrillic source it needs a Cyrillic letter. Russian software is
///   full of English (product names, file names, untranslated panels) that
///   the Russian model can only mangle ("task" came back as "Tusk") or loop
///   on. Latin sources get no such check: German and English share the
///   alphabet, so there is nothing to tell them apart by.
fn worth_translating(text: &str, script: Script) -> bool {
    if text.chars().filter(|c| c.is_alphabetic()).count() < 2 {
        return false;
    }
    match script {
        Script::Cyrillic => text.chars().any(is_cyrillic),
        Script::Latin | Script::Greek => true,
    }
}

fn is_cyrillic(c: char) -> bool {
    matches!(c, '\u{0400}'..='\u{04FF}' | '\u{0500}'..='\u{052F}')
}

/// The median height of the block's lines: a block's own box spans all of
/// them, and one tall line (a capital-heavy one, say) should not set the size.
fn line_height(block: &TextBlock) -> u32 {
    let mut heights: Vec<u32> = block.lines.iter().map(|l| l.rect.height).collect();
    if heights.is_empty() {
        return block.rect.height;
    }
    heights.sort_unstable();
    heights[heights.len() / 2]
}

/// Translate each text once, in order, reporting progress over the distinct
/// texts: a UI repeats the same labels ("OK", column headers), and on an old
/// CPU every Marian call costs seconds. A text that fails to translate is
/// reported and left as `None`, so its original stays visible.
fn translate_all(
    texts: &[&str],
    mut translate: impl FnMut(&str) -> Result<String>,
    mut progress: impl FnMut(usize, usize),
) -> Vec<Option<String>> {
    let mut distinct: Vec<&str> = Vec::new();
    for &text in texts {
        if !distinct.contains(&text) {
            distinct.push(text);
        }
    }

    let total = distinct.len();
    let mut cache: HashMap<&str, Option<String>> = HashMap::with_capacity(total);
    for (index, &text) in distinct.iter().enumerate() {
        progress(index + 1, total);
        let translated = match translate(text) {
            // A blank result would erase the source text and put nothing in
            // its place; keeping the original is more use to the reader.
            Ok(translated) if translated.trim().is_empty() => None,
            Ok(translated) => Some(translated),
            Err(err) => {
                eprintln!("\ncould not translate {text:?}: {err:#}");
                None
            }
        };
        cache.insert(text, translated);
    }

    texts.iter().map(|text| cache[text].clone()).collect()
}

/// Decode an image file, refusing one larger than OCR reads before it is
/// decoded: a 32-bit process with a Marian model loaded has no room for a
/// gigabyte-sized RGB buffer.
pub fn load_image(path: &Path) -> Result<RgbImage> {
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    reader.limits(limits);
    Ok(reader.decode()?.into_rgb8())
}

/// Write `image` to `screenshots/<pair>-YYYYMMDD-HHMMSS.png` beside the
/// executable (like the default model folder), returning the path.
pub fn save(image: &RgbImage, pair_id: &str) -> Result<PathBuf> {
    let exe = std::env::current_exe().context("could not determine executable path")?;
    let dir = exe
        .parent()
        .context("executable has no parent directory")?
        .join(OUTPUT_DIR);
    save_in(&dir, image, pair_id)
}

fn save_in(dir: &Path, image: &RgbImage, pair_id: &str) -> Result<PathBuf> {
    fs::create_dir_all(dir).with_context(|| format!("could not create {}", dir.display()))?;
    let stem = format!("{pair_id}-{}", timestamp());
    // Two captures within a second (or two processes) would otherwise
    // overwrite each other, so claim the name before writing to it.
    for n in 1u32.. {
        let path = match n {
            1 => dir.join(format!("{stem}.png")),
            n => dir.join(format!("{stem}-{n}.png")),
        };
        let file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("could not create {}", path.display()))
            }
        };
        let mut writer = io::BufWriter::new(file);
        image
            .write_to(&mut writer, image::ImageFormat::Png)
            .and_then(|()| writer.flush().map_err(image::ImageError::IoError))
            .with_context(|| format!("could not write {}", path.display()))?;
        return Ok(path);
    }
    unreachable!("some suffix is free")
}

/// Show `path` in the default image viewer (Windows Picture and Fax Viewer
/// on XP).
pub fn open(path: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL};

        let wide = |s: &std::ffi::OsStr| s.encode_wide().chain(Some(0)).collect::<Vec<u16>>();
        let verb = wide("open".as_ref());
        let file = wide(path.as_os_str());
        // SAFETY: both strings are NUL-terminated and outlive the call; the
        // other pointers may be null.
        let result = unsafe {
            ShellExecuteW(
                std::ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                SW_SHOWNORMAL,
            )
        };
        // Anything above 32 is success; below is an error code.
        if result as usize <= 32 {
            bail!("ShellExecute failed (error {})", result as usize);
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let opener = if cfg!(target_os = "macos") {
            "open"
        } else {
            "xdg-open"
        };
        let mut child = std::process::Command::new(opener)
            .arg(path)
            .spawn()
            .with_context(|| format!("could not run {opener}"))?;
        // Reap it without blocking the prompt, or each one lingers as a zombie.
        std::thread::spawn(move || child.wait());
        Ok(())
    }
}

/// Local time as `YYYYMMDD-HHMMSS`.
fn timestamp() -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::GetLocalTime;
        // SAFETY: GetLocalTime only writes the SYSTEMTIME it is given.
        let t = unsafe {
            let mut t = std::mem::zeroed();
            GetLocalTime(&mut t);
            t
        };
        format!(
            "{:04}{:02}{:02}-{:02}{:02}{:02}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
        )
    }
    #[cfg(not(windows))]
    {
        // Development builds only, so UTC rather than a timezone dependency.
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format_utc(secs)
    }
}

/// `secs` since the Unix epoch as `YYYYMMDD-HHMMSS` (UTC), using Howard
/// Hinnant's days-to-civil algorithm.
#[cfg_attr(windows, allow(dead_code))]
fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::{Rect, TextLine};

    #[test]
    fn translates_each_distinct_text_once() {
        let mut calls = Vec::new();
        let mut reports = Vec::new();
        let out = translate_all(
            &["OK", "Abbrechen", "OK"],
            |text| {
                calls.push(text.to_owned());
                Ok(text.to_uppercase())
            },
            |done, total| reports.push((done, total)),
        );
        assert_eq!(
            out,
            [
                Some("OK".into()),
                Some("ABBRECHEN".into()),
                Some("OK".into())
            ]
        );
        assert_eq!(calls, ["OK", "Abbrechen"]);
        assert_eq!(reports, [(1, 2), (2, 2)]);
    }

    #[test]
    fn a_blank_translation_counts_as_failed() {
        let out = translate_all(&["Fertig"], |_| Ok("  ".into()), |_, _| {});
        assert_eq!(out, [None]);
    }

    #[test]
    fn refuses_images_larger_than_ocr_reads() {
        let path =
            std::env::temp_dir().join(format!("lg-translate-big-{}.png", std::process::id()));
        image::GrayImage::new(MAX_IMAGE_SIDE + 1, 1)
            .save(&path)
            .unwrap();
        assert!(load_image(&path).is_err());
        fs::remove_file(&path).ok();
    }

    #[test]
    fn a_failed_translation_leaves_only_that_block_out() {
        let out = translate_all(
            &["gut", "schlecht"],
            |text| match text {
                "gut" => Ok("good".into()),
                _ => bail!("boom"),
            },
            |_, _| {},
        );
        assert_eq!(out, [Some("good".into()), None]);
    }

    #[test]
    fn letters_decide_what_is_translated() {
        assert!(worth_translating("Datei", Script::Latin));
        assert!(worth_translating("Файл 2", Script::Cyrillic));
        assert!(!worth_translating("12:30 — 45%", Script::Latin));
        assert!(!worth_translating("", Script::Cyrillic));
        // A lone letter is an icon or a window button.
        assert!(!worth_translating("х", Script::Cyrillic));
        assert!(!worth_translating("o 3", Script::Latin));
    }

    #[test]
    fn cyrillic_sources_leave_latin_text_alone() {
        assert!(!worth_translating(
            "Finds direct repeats.",
            Script::Cyrillic
        ));
        assert!(!worth_translating("movie333.mp4", Script::Cyrillic));
        assert!(worth_translating(
            "Query task: Чтение документа",
            Script::Cyrillic
        ));
        // Latin pairs can't tell German from English, so translate both.
        assert!(worth_translating("Finds direct repeats.", Script::Latin));
    }

    #[test]
    fn line_height_is_the_median_line() {
        let line = |height| TextLine {
            rect: Rect::new(0, 0, 10, height),
            text: "x".into(),
            score: 1.0,
        };
        let block = TextBlock {
            rect: Rect::new(0, 0, 10, 100),
            lines: vec![line(20), line(40), line(22)],
            text: "x x x".into(),
        };
        assert_eq!(line_height(&block), 22);
    }

    #[test]
    fn formats_utc_timestamps() {
        assert_eq!(format_utc(0), "19700101-000000");
        assert_eq!(format_utc(951_782_400), "20000229-000000"); // leap day
        assert_eq!(format_utc(1_797_528_245), "20261217-172405");
    }

    #[test]
    fn save_never_overwrites() {
        let dir = std::env::temp_dir().join(format!("lg-translate-save-{}", std::process::id()));
        let image = RgbImage::new(2, 2);
        let first = save_in(&dir, &image, "de-en").unwrap();
        let second = save_in(&dir, &image, "de-en").unwrap();
        assert_ne!(first, second);
        assert!(first.exists() && second.exists());
        assert!(first
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("de-en-"));
        fs::remove_dir_all(&dir).ok();
    }
}
