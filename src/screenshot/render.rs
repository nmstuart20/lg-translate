//! Painting translations over the text they replace.
//!
//! Each block's box is filled with the colour around it, then the
//! translation is drawn in black or white, word-wrapped to the box and shrunk
//! until it fits. The font is DejaVu Sans, compiled in, so the output looks
//! the same on every machine whatever fonts it has (XP has no Cyrillic- or
//! Greek-complete sans to fall back on).

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};
use image::{Rgb, RgbImage};

use crate::ocr::Rect;

/// DejaVu Sans 2.37: Bitstream Vera licence plus public-domain changes (see
/// `assets/fonts/LICENSE-DejaVu.txt`). Latin, Cyrillic and Greek complete.
const FONT: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans.ttf");

/// The smallest text size, in pixels of font height, before giving up on
/// fitting and letting the text run past the bottom of its box. Below this
/// DejaVu stops being readable on a screenshot.
pub const MIN_PX: f32 = 9.0;

/// Font height for text whose OCR line box is `line_height` pixels tall.
/// The detector's boxes are padded around the ink (see `UNCLIP_RATIO` in
/// `ocr::detect`), so the box is taller than the text it holds.
const PX_PER_LINE_HEIGHT: f32 = 0.8;

/// Space kept between the box's left edge and the text, in pixels.
const PAD_X: f32 = 1.0;

/// One translation to paint.
pub struct Label<'a> {
    /// Where the source text was, in image pixels.
    pub rect: Rect,
    pub text: &'a str,
    /// Height of one source line's box, which sets the starting text size.
    pub line_height: u32,
}

/// Paint every label onto `image`.
pub fn paint(image: &mut RgbImage, labels: &[Label]) {
    let font = FontRef::try_from_slice(FONT).expect("embedded DejaVu Sans parses");
    let (width, height) = image.dimensions();

    // Sample every background before painting any, so a box that overlaps a
    // neighbour does not pick up the neighbour's fill as its own border.
    let fills: Vec<(Rect, Rgb<u8>)> = labels
        .iter()
        .map(|label| {
            let rect = label.rect.clip(width, height);
            (rect, background(image, rect))
        })
        .collect();

    // All fills before any text, so a box filled later cannot paint over text
    // that ran past the bottom of an earlier one.
    for &(rect, colour) in &fills {
        fill(image, rect, colour);
    }
    for (label, &(rect, colour)) in labels.iter().zip(&fills) {
        if rect.width == 0 || rect.height == 0 || label.text.trim().is_empty() {
            continue;
        }
        let start = (label.line_height as f32 * PX_PER_LINE_HEIGHT).max(MIN_PX);
        let (px, lines) = fit(&font, label.text, rect, start);
        draw_lines(image, &font, px, rect, &lines, colour, ink_for(colour));
    }
}

/// The per-channel median of the pixels on `rect`'s edge. The detector pads
/// its boxes, so the edge is the background just outside the text; the median
/// ignores the odd glyph stroke or underline that does reach it.
pub fn background(image: &RgbImage, rect: Rect) -> Rgb<u8> {
    if rect.width == 0 || rect.height == 0 {
        return Rgb([255, 255, 255]);
    }
    let (x0, y0) = (rect.x, rect.y);
    let (x1, y1) = (rect.right() - 1, rect.bottom() - 1);

    let mut samples: Vec<Rgb<u8>> = Vec::new();
    for x in x0..=x1 {
        samples.push(*image.get_pixel(x, y0));
        if y1 != y0 {
            samples.push(*image.get_pixel(x, y1));
        }
    }
    for y in y0 + 1..y1 {
        samples.push(*image.get_pixel(x0, y));
        if x1 != x0 {
            samples.push(*image.get_pixel(x1, y));
        }
    }

    let mut colour = [0u8; 3];
    for (channel, value) in colour.iter_mut().enumerate() {
        let mut values: Vec<u8> = samples.iter().map(|p| p.0[channel]).collect();
        values.sort_unstable();
        *value = values[values.len() / 2];
    }
    Rgb(colour)
}

/// Black on light backgrounds, white on dark ones: whichever contrasts more
/// (WCAG relative luminance, so a saturated blue title bar gets white).
pub fn ink_for(background: Rgb<u8>) -> Rgb<u8> {
    let linear = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.039_28 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let [r, g, b] = background.0;
    let luminance = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
    // Contrast with black is (L + 0.05) / 0.05, with white 1.05 / (L + 0.05);
    // they are equal at L = sqrt(1.05 * 0.05) - 0.05.
    if luminance > 0.179 {
        Rgb([0, 0, 0])
    } else {
        Rgb([255, 255, 255])
    }
}

fn fill(image: &mut RgbImage, rect: Rect, colour: Rgb<u8>) {
    for y in rect.y..rect.bottom() {
        for x in rect.x..rect.right() {
            image.put_pixel(x, y, colour);
        }
    }
}

/// The largest size from `start_px` down to [`MIN_PX`] at which `text`,
/// wrapped to the box's width, also fits its height; failing that,
/// [`MIN_PX`] and whatever height the text needs.
fn fit(font: &FontRef, text: &str, rect: Rect, start_px: f32) -> (f32, Vec<String>) {
    let max_width = (rect.width as f32 - 2.0 * PAD_X).max(1.0);
    let mut px = start_px.max(MIN_PX);
    loop {
        let scaled = font.as_scaled(PxScale::from(px));
        let lines = wrap(text, max_width, |s| text_width(&scaled, s));
        let height = lines.len() as f32 * scaled.height();
        if height <= rect.height as f32 || px <= MIN_PX {
            return (px, lines);
        }
        px = (px - 0.5).max(MIN_PX);
    }
}

/// Greedy word wrap to `max_width`, measuring with `measure`. A word wider
/// than a whole line is broken between characters rather than left to run
/// over whatever is to the right of the box.
pub fn wrap(text: &str, max_width: f32, measure: impl Fn(&str) -> f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();

    for word in text.split_whitespace() {
        let candidate = if line.is_empty() {
            word.to_owned()
        } else {
            format!("{line} {word}")
        };
        if measure(&candidate) <= max_width {
            line = candidate;
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line));
        }
        if measure(word) <= max_width {
            line = word.to_owned();
            continue;
        }
        for ch in word.chars() {
            line.push(ch);
            if measure(&line) > max_width && line.chars().count() > 1 {
                line.pop();
                lines.push(std::mem::take(&mut line));
                line.push(ch);
            }
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

fn text_width<F: Font>(font: &impl ScaleFont<F>, text: &str) -> f32 {
    let mut width = 0.0;
    let mut previous = None;
    for ch in text.chars() {
        let id = font.glyph_id(ch);
        if let Some(previous) = previous {
            width += font.kern(previous, id);
        }
        width += font.h_advance(id);
        previous = Some(id);
    }
    width
}

/// Draw `lines` at `px`, left-aligned in `rect` and centred vertically when
/// they fit (otherwise from the top, running past the bottom). Glyph
/// coverage blends `ink` over `paper`, the fill under the text.
fn draw_lines(
    image: &mut RgbImage,
    font: &FontRef,
    px: f32,
    rect: Rect,
    lines: &[String],
    paper: Rgb<u8>,
    ink: Rgb<u8>,
) {
    let scale = PxScale::from(px);
    let scaled = font.as_scaled(scale);
    let block_height = lines.len() as f32 * scaled.height();
    let top = rect.y as f32 + ((rect.height as f32 - block_height) / 2.0).max(0.0);
    let (width, height) = image.dimensions();

    for (index, line) in lines.iter().enumerate() {
        let baseline = top + index as f32 * scaled.height() + scaled.ascent();
        let mut x = rect.x as f32 + PAD_X;
        let mut previous = None;
        for ch in line.chars() {
            let id = scaled.glyph_id(ch);
            if let Some(previous) = previous {
                x += scaled.kern(previous, id);
            }
            previous = Some(id);
            let glyph = id.with_scale_and_position(scale, point(x, baseline));
            x += scaled.h_advance(id);

            let Some(outline) = font.outline_glyph(glyph) else {
                continue; // whitespace
            };
            let bounds = outline.px_bounds();
            outline.draw(|gx, gy, coverage| {
                let px = bounds.min.x as i64 + i64::from(gx);
                let py = bounds.min.y as i64 + i64::from(gy);
                if px < 0 || py < 0 || px >= i64::from(width) || py >= i64::from(height) {
                    return;
                }
                let coverage = coverage.clamp(0.0, 1.0);
                if coverage <= 0.0 {
                    return; // or the glyph's whole bounding box gets painted
                }
                let pixel = image.get_pixel_mut(px as u32, py as u32);
                // Blend over the fill, not over what is there, so text that
                // ran past its box still reads against its own background.
                let under = if rect_contains(rect, px as u32, py as u32) {
                    *pixel
                } else {
                    paper
                };
                for c in 0..3 {
                    let mixed =
                        f32::from(under.0[c]) * (1.0 - coverage) + f32::from(ink.0[c]) * coverage;
                    pixel.0[c] = mixed.round() as u8;
                }
            });
        }
    }
}

fn rect_contains(rect: Rect, x: u32, y: u32) -> bool {
    x >= rect.x && x < rect.right() && y >= rect.y && y < rect.bottom()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character is 10 px wide, spaces included.
    fn mono(s: &str) -> f32 {
        s.chars().count() as f32 * 10.0
    }

    #[test]
    fn wraps_at_word_boundaries() {
        assert_eq!(
            wrap("the quick brown fox", 110.0, mono),
            ["the quick", "brown fox"]
        );
    }

    #[test]
    fn keeps_short_text_on_one_line_and_collapses_spaces() {
        assert_eq!(wrap("  Cancel \n", 100.0, mono), ["Cancel"]);
        assert!(wrap("   ", 100.0, mono).is_empty());
    }

    #[test]
    fn breaks_a_word_longer_than_the_line() {
        assert_eq!(
            wrap("a connectionsettings b", 50.0, mono),
            ["a", "conne", "ction", "setti", "ngs b"]
        );
    }

    #[test]
    fn always_places_at_least_one_character_per_line() {
        assert_eq!(wrap("abc", 5.0, mono), ["a", "b", "c"]);
    }

    #[test]
    fn background_is_the_median_of_the_edge() {
        let mut image = RgbImage::from_pixel(10, 6, Rgb([200, 200, 200]));
        // Dark "text" inside the box, plus one stroke touching the edge.
        for x in 3..7 {
            for y in 2..4 {
                image.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
        image.put_pixel(4, 0, Rgb([0, 0, 0]));
        assert_eq!(
            background(&image, Rect::new(0, 0, 10, 6)),
            Rgb([200, 200, 200])
        );
    }

    #[test]
    fn background_of_a_single_pixel_box() {
        let mut image = RgbImage::from_pixel(3, 3, Rgb([1, 2, 3]));
        image.put_pixel(1, 1, Rgb([9, 8, 7]));
        assert_eq!(background(&image, Rect::new(1, 1, 1, 1)), Rgb([9, 8, 7]));
    }

    #[test]
    fn picks_contrasting_ink() {
        assert_eq!(ink_for(Rgb([255, 255, 255])), Rgb([0, 0, 0]));
        assert_eq!(ink_for(Rgb([212, 208, 200])), Rgb([0, 0, 0])); // XP/2000 grey
        assert_eq!(ink_for(Rgb([0, 0, 0])), Rgb([255, 255, 255]));
        assert_eq!(ink_for(Rgb([0, 84, 227])), Rgb([255, 255, 255])); // XP title bar
    }

    #[test]
    fn fit_shrinks_until_the_text_fits() {
        let font = FontRef::try_from_slice(FONT).unwrap();
        let rect = Rect::new(0, 0, 120, 20);
        let (px, lines) = fit(&font, "Connection settings", rect, 20.0);
        assert!((MIN_PX..20.0).contains(&px), "px = {px}");
        let scaled = font.as_scaled(PxScale::from(px));
        assert!(lines.len() as f32 * scaled.height() <= 20.0);
        for line in &lines {
            assert!(text_width(&scaled, line) <= 120.0 - 2.0 * PAD_X);
        }
    }

    #[test]
    fn fit_stops_at_the_minimum_size_and_overflows() {
        let font = FontRef::try_from_slice(FONT).unwrap();
        let rect = Rect::new(0, 0, 60, 10);
        let (px, lines) = fit(&font, "Could not connect to the server", rect, 16.0);
        assert_eq!(px, MIN_PX);
        assert!(lines.len() > 1);
    }

    #[test]
    fn paint_replaces_the_text_and_leaves_the_rest() {
        let mut image = RgbImage::from_pixel(200, 40, Rgb([255, 255, 255]));
        for x in 12..60 {
            image.put_pixel(x, 15, Rgb([0, 0, 0])); // the "source text"
        }
        let rect = Rect::new(8, 8, 100, 20);
        paint(
            &mut image,
            &[Label {
                rect,
                text: "Done",
                line_height: 20,
            }],
        );
        // Something dark was drawn inside the box...
        let inked = (rect.y..rect.bottom())
            .flat_map(|y| (rect.x..rect.right()).map(move |x| (x, y)))
            .filter(|&(x, y)| image.get_pixel(x, y).0[0] < 128)
            .count();
        assert!(inked > 10, "inked = {inked}");
        // ...the old line's tail past "Done" is gone, and outside is untouched.
        assert_eq!(*image.get_pixel(58, 15), Rgb([255, 255, 255]));
        assert_eq!(*image.get_pixel(150, 15), Rgb([255, 255, 255]));
    }
}
