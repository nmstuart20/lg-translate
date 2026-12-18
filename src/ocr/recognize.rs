//! Text recognition with a PP-OCRv5 mobile (PP-LCNetV3 + SVTR) recognizer.
//!
//! Each detected line is cropped, scaled to the 48 px height the model was
//! trained on and read in one pass. The model emits a character distribution
//! per horizontal step, which CTC greedy decoding turns into text.

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use image::{imageops, RgbImage};
use tract_onnx::prelude::*;

use super::{Rect, TextLine};

/// Input height the recognizer was trained on.
const HEIGHT: u32 = 48;
/// Widest crop fed to the model; longer lines are squeezed to fit. Long
/// enough for a full-width line of UI text at 48 px height.
const MAX_WIDTH: u32 = 1280;
/// Narrower crops are padded out to this width, as PaddleOCR does: short
/// words ("OK", "Отмена") read noticeably better with the padding.
const MIN_INPUT_WIDTH: u32 = 320;
/// Lines the model is less sure of than this are usually icons or noise.
const MIN_SCORE: f32 = 0.5;

pub struct Recognizer {
    plan: Arc<TypedRunnableModel>,
    /// Output class `i` is `charset[i - 1]`; class 0 is the CTC blank.
    charset: Vec<String>,
}

impl Recognizer {
    /// Load the model at `model_path`; `dict` is its character set, one
    /// character per line.
    pub fn load(model_path: &Path, dict: &str) -> Result<Self> {
        let charset = parse_charset(dict);
        let model = tract_onnx::onnx()
            .model_for_path(model_path)
            .with_context(|| format!("reading {}", model_path.display()))?;
        // Symbolic width: every line has its own aspect ratio.
        let width = model.sym("w");
        let shape: TVec<TDim> = tvec![1.into(), 3.into(), TDim::Val(HEIGHT.into()), width.into()];
        let plan = model
            .with_input_fact(0, f32::fact(shape).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self { plan, charset })
    }

    /// Read the text inside `rect`, or `None` if it holds nothing legible.
    pub fn recognize(&self, image: &RgbImage, rect: Rect) -> Result<Option<TextLine>> {
        let rect = rect.clip(image.width(), image.height());
        if rect.width == 0 || rect.height == 0 {
            return Ok(None);
        }
        let crop = imageops::crop_imm(image, rect.x, rect.y, rect.width, rect.height).to_image();
        let input = preprocess(&crop);
        let outputs = self.plan.run(tvec!(input.into()))?;
        let output = outputs.first().context("recognizer returned no outputs")?;

        let &[1, steps, classes] = output.shape() else {
            anyhow::bail!("unexpected recognizer output shape {:?}", output.shape());
        };
        // The dictionary plus the blank, and the space PaddleOCR appends.
        ensure!(
            classes == self.charset.len() + 1,
            "recognizer has {classes} classes but its dictionary gives {}",
            self.charset.len() + 1
        );
        let probs = output.try_as_plain_ram()?.as_slice::<f32>()?;
        let (text, score) = ctc_greedy_decode(probs, steps, classes, &self.charset);

        let text = text.trim().to_string();
        if text.is_empty() || score < MIN_SCORE {
            return Ok(None);
        }
        Ok(Some(TextLine { rect, text, score }))
    }
}

/// The recognizer's output classes after the blank, from a PaddleOCR
/// dictionary: one character per line, then the space PaddleOCR adds
/// (`use_space_char`).
fn parse_charset(text: &str) -> Vec<String> {
    // Only line endings are stripped: a line holding a single space is a
    // real entry in PaddleOCR's dictionaries.
    let mut charset: Vec<String> = text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .collect();
    if charset.last().is_some_and(String::is_empty) {
        charset.pop(); // the file's final newline
    }
    charset.push(" ".to_string());
    charset
}

/// Width a `width` x `height` crop scales to at [`HEIGHT`].
fn scaled_width(width: u32, height: u32) -> u32 {
    let scaled = (f64::from(width) * f64::from(HEIGHT) / f64::from(height)).ceil() as u32;
    scaled.clamp(1, MAX_WIDTH)
}

/// Scale to [`HEIGHT`], keeping the aspect ratio, normalize to `[-1, 1]` and
/// pad on the right with zeros (mid grey) to at least [`MIN_INPUT_WIDTH`].
///
/// Lanczos rather than bilinear: screenshot text is often 11-15 px tall, and
/// the sharper upscale to 48 px makes a large difference to accuracy on small
/// Cyrillic text. Channels go in BGR order, which is what PaddleOCR trains
/// and infers with (it reads images with OpenCV).
fn preprocess(crop: &RgbImage) -> Tensor {
    let (w, h) = crop.dimensions();
    let width = scaled_width(w, h);
    let resized = imageops::resize(crop, width, HEIGHT, imageops::FilterType::Lanczos3);
    let (w, h) = (width.max(MIN_INPUT_WIDTH) as usize, HEIGHT as usize);
    let mut data = vec![0f32; 3 * h * w];
    for (x, y, pixel) in resized.enumerate_pixels() {
        let offset = y as usize * w + x as usize;
        for (c, value) in pixel.0.iter().rev().enumerate() {
            data[c * h * w + offset] = f32::from(*value) / 127.5 - 1.0;
        }
    }
    tract_ndarray::Array4::from_shape_vec((1, 3, h, w), data)
        .expect("buffer sized for the shape")
        .into_tensor()
}

/// CTC best-path decoding: take the likeliest class at each step, collapse
/// runs of the same class and drop blanks (class 0).
///
/// Returns the text and the mean probability of the characters kept, the
/// confidence PaddleOCR reports. `probs` is `steps` rows of `classes`
/// probabilities; the PP-OCR exports end in a softmax already.
fn ctc_greedy_decode(
    probs: &[f32],
    steps: usize,
    classes: usize,
    charset: &[String],
) -> (String, f32) {
    debug_assert_eq!(probs.len(), steps * classes);
    let mut text = String::new();
    let mut score_sum = 0.0;
    let mut kept = 0usize;
    let mut previous = 0usize;

    for row in probs.chunks_exact(classes) {
        let (best, p) =
            row.iter()
                .copied()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |acc, (i, p)| {
                        if p > acc.1 {
                            (i, p)
                        } else {
                            acc
                        }
                    },
                );
        if best != 0 && best != previous {
            if let Some(ch) = charset.get(best - 1) {
                text.push_str(ch);
                score_sum += p;
                kept += 1;
            }
        }
        previous = best;
    }

    let score = if kept == 0 {
        0.0
    } else {
        score_sum / kept as f32
    };
    (text, score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn charset(chars: &str) -> Vec<String> {
        parse_charset(&chars.chars().map(|c| format!("{c}\n")).collect::<String>())
    }

    /// One-hot-ish rows: `classes[i]` gets probability `p`, the rest share
    /// what is left.
    fn rows(picks: &[(usize, f32)], classes: usize) -> Vec<f32> {
        let mut probs = Vec::new();
        for &(class, p) in picks {
            let rest = (1.0 - p) / (classes - 1) as f32;
            probs.extend((0..classes).map(|i| if i == class { p } else { rest }));
        }
        probs
    }

    #[test]
    fn parses_dictionary_keeping_space_entry() {
        let set = parse_charset(" \n!\nа\r\nб\n");
        assert_eq!(set, [" ", "!", "а", "б", " "]);
        let set = parse_charset("a\nb");
        assert_eq!(set, ["a", "b", " "]);
    }

    #[test]
    fn decodes_collapsing_repeats_and_dropping_blanks() {
        let set = charset("abc");
        // Classes: blank, a, b, c, space. Steps: a a _ a b _ b c.
        let classes = set.len() + 1;
        let picks = [
            (1, 0.9),
            (1, 0.9),
            (0, 0.9),
            (1, 0.8),
            (2, 0.7),
            (0, 0.9),
            (2, 0.9),
            (3, 0.6),
        ];
        let (text, score) = ctc_greedy_decode(&rows(&picks, classes), picks.len(), classes, &set);
        assert_eq!(text, "aabbc");
        // Mean of the first step of each kept run: 0.9, 0.8, 0.7, 0.9, 0.6.
        assert!((score - 0.78).abs() < 1e-5, "score {score}");
    }

    #[test]
    fn decodes_cyrillic_and_the_appended_space() {
        let set = charset("пиво");
        let space = set.len(); // last class
        let picks = [
            (1, 0.9),
            (2, 0.9),
            (0, 0.9),
            (space, 0.9),
            (3, 0.9),
            (4, 0.9),
        ];
        let classes = set.len() + 1;
        let (text, _) = ctc_greedy_decode(&rows(&picks, classes), picks.len(), classes, &set);
        assert_eq!(text, "пи во");
    }

    #[test]
    fn all_blank_is_empty_with_zero_score() {
        let set = charset("ab");
        let classes = set.len() + 1;
        let picks = [(0, 0.99); 5];
        let (text, score) = ctc_greedy_decode(&rows(&picks, classes), 5, classes, &set);
        assert_eq!(text, "");
        assert_eq!(score, 0.0);
    }

    #[test]
    fn scaled_width_keeps_aspect_and_clamps() {
        assert_eq!(scaled_width(100, 24), 200);
        assert_eq!(scaled_width(1, 480), 1);
        assert_eq!(scaled_width(4000, 20), MAX_WIDTH);
    }

    #[test]
    fn preprocess_pads_short_crops_and_orders_bgr() {
        let crop = RgbImage::from_pixel(24, 24, image::Rgb([255, 0, 0]));
        let tensor = preprocess(&crop);
        assert_eq!(tensor.shape(), [1, 3, 48, MIN_INPUT_WIDTH as usize]);
        let data = tensor
            .try_as_plain_ram()
            .unwrap()
            .as_slice::<f32>()
            .unwrap();
        let plane = 48 * MIN_INPUT_WIDTH as usize;
        // Pure red: blue plane first (-1), red plane last (+1).
        assert!((data[0] + 1.0).abs() < 0.05, "{}", data[0]);
        assert!((data[2 * plane] - 1.0).abs() < 0.05, "{}", data[2 * plane]);
        // The padding is zero.
        assert_eq!(data[MIN_INPUT_WIDTH as usize - 1], 0.0);
    }
}
