//! Text detection with the PP-OCRv3 DB (differentiable binarization) model.
//!
//! The model turns an image into a per-pixel "this is text" probability map.
//! Everything after that is done here without OpenCV: threshold the map, flood
//! fill the connected regions, and grow each region's bounding box back out,
//! since DB is trained to predict text regions shrunk towards their centre.
//!
//! Boxes stay axis-aligned: screenshots are never rotated, which spares the
//! rotated-rectangle and polygon work PaddleOCR does for photos.

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use image::{imageops, RgbImage};
use tract_onnx::prelude::*;

use super::Rect;

/// Longest side fed to the detector. Bigger finds smaller text but costs
/// quadratically more time, which matters on XP-era CPUs.
const MAX_SIDE: u32 = 960;
/// The network downsamples by 32, so both sides must be multiples of it.
const ALIGN: u32 = 32;
/// ImageNet statistics, applied per input channel exactly as PaddleOCR does.
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Probability above which a map pixel counts as text (PaddleOCR's default).
const PIXEL_THRESHOLD: f32 = 0.3;
/// A region whose mean probability is lower than this is noise, not text
/// (PaddleOCR's `box_thresh`).
const BOX_THRESHOLD: f32 = 0.6;
/// How far to grow the shrunk regions back out (PaddleOCR's `unclip_ratio`).
const UNCLIP_RATIO: f32 = 1.5;
/// Regions thinner than this, in map pixels, are dropped before unclipping,
/// and boxes thinner than this plus 2 after it (PaddleOCR's `min_size`).
const MIN_MAP_SIDE: u32 = 3;
/// Larger images are refused: `imageops::resize` keeps a float buffer as
/// wide as the source, which a 32-bit process cannot afford for, say, a
/// 100000 px strip. Two 4K monitors side by side are 7680 px.
pub const MAX_IMAGE_SIDE: u32 = 8192;
/// Final boxes shorter than this, in source pixels, cannot hold legible text.
const MIN_SOURCE_HEIGHT: u32 = 3;

/// Optimized plans kept per input size. Screenshots of the same window or
/// screen come back at the same size, so a handful covers a session.
const PLAN_CACHE: usize = 4;

pub struct Detector {
    /// The parsed graph, re-optimized for each new input size.
    model: InferenceModel,
    /// Most recently used first.
    plans: Vec<((u32, u32), Arc<TypedRunnableModel>)>,
}

impl Detector {
    pub fn load(path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("reading {}", path.display()))?;
        Ok(Self {
            model,
            plans: Vec::new(),
        })
    }

    /// The plan for a `width` x `height` input, optimizing one if needed.
    ///
    /// Concrete shapes rather than one plan with symbolic height and width:
    /// tract cannot prove the feature pyramid's upsampled levels line up for
    /// a symbolic size, even one declared as a multiple of 32.
    fn plan(&mut self, width: u32, height: u32) -> Result<Arc<TypedRunnableModel>> {
        let key = (width, height);
        if let Some(index) = self.plans.iter().position(|(k, _)| *k == key) {
            let entry = self.plans.remove(index);
            self.plans.insert(0, entry);
        } else {
            let shape = [1, 3, height as usize, width as usize];
            let plan = self
                .model
                .clone()
                .with_input_fact(0, f32::fact(shape).into())?
                .into_optimized()?
                .into_runnable()?;
            self.plans.truncate(PLAN_CACHE - 1);
            self.plans.insert(0, (key, plan));
        }
        Ok(Arc::clone(&self.plans[0].1))
    }

    /// Boxes around every text line in `image`, in its own pixel coordinates.
    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<Rect>> {
        let (src_w, src_h) = image.dimensions();
        ensure!(src_w > 0 && src_h > 0, "empty image");
        ensure!(
            src_w.max(src_h) <= MAX_IMAGE_SIDE,
            "image is {src_w}x{src_h}; OCR reads images up to {MAX_IMAGE_SIDE} px a side"
        );

        let (map_w, map_h) = input_size(src_w, src_h);
        let input = preprocess(image, map_w, map_h);
        let outputs = self.plan(map_w, map_h)?.run(tvec!(input.into()))?;
        let output = outputs.first().context("detector returned no outputs")?;

        let &[1, 1, out_h, out_w] = output.shape() else {
            anyhow::bail!("unexpected detector output shape {:?}", output.shape());
        };
        ensure!(
            (out_w, out_h) == (map_w as usize, map_h as usize),
            "detector output {out_w}x{out_h} does not match its {map_w}x{map_h} input"
        );
        let probs = output.try_as_plain_ram()?.as_slice::<f32>()?;

        let boxes = find_regions(probs, map_w, map_h)
            .into_iter()
            .filter_map(|region| {
                let rect = region.rect();
                // Sides measured between pixel centres, as PaddleOCR does
                // on contour points: a 3 px wide stroke is 2 px across.
                if (rect.width - 1).min(rect.height - 1) < MIN_MAP_SIDE {
                    return None;
                }
                if box_score(probs, map_w, rect) < BOX_THRESHOLD {
                    return None;
                }
                let rect = unclip(rect, map_w, map_h);
                if (rect.width - 1).min(rect.height - 1) < MIN_MAP_SIDE + 2 {
                    return None;
                }
                let rect = map_to_source(rect, (map_w, map_h), (src_w, src_h));
                (rect.height >= MIN_SOURCE_HEIGHT).then_some(rect)
            })
            .collect();
        Ok(boxes)
    }
}

/// The detector input size for a `width` x `height` image: the long side
/// capped at [`MAX_SIDE`], both sides rounded to a multiple of [`ALIGN`].
fn input_size(width: u32, height: u32) -> (u32, u32) {
    let scale = (f64::from(MAX_SIDE) / f64::from(width.max(height))).min(1.0);
    let align = |n: u32| {
        let scaled = (f64::from(n) * scale / f64::from(ALIGN)).round() as u32;
        scaled.max(1) * ALIGN
    };
    (align(width), align(height))
}

/// Resize to the detector input size and normalize into an NCHW tensor.
fn preprocess(image: &RgbImage, width: u32, height: u32) -> Tensor {
    let resized = imageops::resize(image, width, height, imageops::FilterType::Triangle);
    let (w, h) = (width as usize, height as usize);
    let mut data = vec![0f32; 3 * h * w];
    for (x, y, pixel) in resized.enumerate_pixels() {
        let offset = y as usize * w + x as usize;
        // BGR, as PaddleOCR feeds its models (it reads images with OpenCV).
        for (c, value) in pixel.0.iter().rev().enumerate() {
            let value = f32::from(*value) / 255.0;
            data[c * h * w + offset] = (value - MEAN[c]) / STD[c];
        }
    }
    tract_ndarray::Array4::from_shape_vec((1, 3, h, w), data)
        .expect("buffer sized for the shape")
        .into_tensor()
}

/// One 8-connected group of above-threshold pixels in the probability map.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Region {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    pixels: u32,
}

impl Region {
    fn rect(&self) -> Rect {
        Rect::new(
            self.min_x,
            self.min_y,
            self.max_x - self.min_x + 1,
            self.max_y - self.min_y + 1,
        )
    }
}

/// Mean probability over the whole of `rect`, background pixels included
/// (PaddleOCR's "fast" box score). Averaging only the region's own pixels
/// would score a thin high-confidence outline, such as a control's border,
/// as confidently as solid text.
fn box_score(probs: &[f32], map_w: u32, rect: Rect) -> f32 {
    let w = map_w as usize;
    let mut sum = 0.0f64;
    for y in rect.y as usize..rect.bottom() as usize {
        let row = &probs[y * w + rect.x as usize..y * w + rect.right() as usize];
        sum += row.iter().map(|&p| f64::from(p)).sum::<f64>();
    }
    (sum / (f64::from(rect.width) * f64::from(rect.height))) as f32
}

/// Flood fill the pixels above [`PIXEL_THRESHOLD`] into connected regions.
///
/// 8-connected, so diagonal strokes don't split a line apart. Uses an explicit
/// stack, since a recursive fill would overflow on a large region.
fn find_regions(probs: &[f32], width: u32, height: u32) -> Vec<Region> {
    let (w, h) = (width as usize, height as usize);
    debug_assert_eq!(probs.len(), w * h);
    // NaN counts as background, like anything at or below the threshold.
    let mut seen: Vec<bool> = probs
        .iter()
        .map(|&p| p.is_nan() || p <= PIXEL_THRESHOLD)
        .collect();
    let mut regions = Vec::new();
    let mut stack = Vec::new();

    for start in 0..probs.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (x, y) = ((start % w) as u32, (start / w) as u32);
        let mut region = Region {
            min_x: x,
            min_y: y,
            max_x: x,
            max_y: y,
            pixels: 0,
        };

        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            region.min_x = region.min_x.min(x as u32);
            region.max_x = region.max_x.max(x as u32);
            region.min_y = region.min_y.min(y as u32);
            region.max_y = region.max_y.max(y as u32);
            region.pixels += 1;

            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    // Mark on discovery so each pixel is pushed only once.
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        regions.push(region);
    }
    regions
}

/// Grow a shrunk DB region back to the full text box, clamped to the map.
///
/// PaddleOCR offsets the region's polygon outwards by
/// `area * ratio / perimeter`; for a rectangle that is the same distance on
/// every side, roughly 0.75x the height for a long line of text.
fn unclip(rect: Rect, map_w: u32, map_h: u32) -> Rect {
    let (w, h) = (rect.width as f32, rect.height as f32);
    let distance = (w * h * UNCLIP_RATIO / (2.0 * (w + h))).round() as u32;
    let x = rect.x.saturating_sub(distance);
    let y = rect.y.saturating_sub(distance);
    let right = (rect.right() + distance).min(map_w);
    let bottom = (rect.bottom() + distance).min(map_h);
    Rect::new(x, y, right - x, bottom - y)
}

/// Scale a rect from probability-map pixels to source image pixels, rounding
/// outwards so the box never loses a sliver of a glyph. Integer arithmetic,
/// so edges that map exactly stay exact.
fn map_to_source(rect: Rect, (map_w, map_h): (u32, u32), (src_w, src_h): (u32, u32)) -> Rect {
    let floor =
        |n: u32, src: u32, map: u32| (u64::from(n) * u64::from(src) / u64::from(map)) as u32;
    let ceil = |n: u32, src: u32, map: u32| {
        (u64::from(n) * u64::from(src)).div_ceil(u64::from(map)) as u32
    };
    let x = floor(rect.x, src_w, map_w).min(src_w);
    let y = floor(rect.y, src_h, map_h).min(src_h);
    let right = ceil(rect.right(), src_w, map_w).clamp(x, src_w);
    let bottom = ceil(rect.bottom(), src_h, map_h).clamp(y, src_h);
    Rect::new(x, y, right - x, bottom - y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probability map with the given rects filled at `p`.
    fn map(width: u32, height: u32, fills: &[(Rect, f32)]) -> Vec<f32> {
        let mut probs = vec![0.0; (width * height) as usize];
        for (rect, p) in fills {
            for y in rect.y..rect.bottom() {
                for x in rect.x..rect.right() {
                    probs[(y * width + x) as usize] = *p;
                }
            }
        }
        probs
    }

    #[test]
    fn input_size_caps_long_side_and_aligns() {
        assert_eq!(input_size(1920, 1080), (960, 544));
        assert_eq!(input_size(1024, 768), (960, 736));
        // Small images are not upscaled, only aligned.
        assert_eq!(input_size(300, 100), (288, 96));
        assert_eq!(input_size(10, 5), (32, 32));
    }

    #[test]
    fn finds_separate_regions_with_bounds_and_scores() {
        let a = Rect::new(2, 3, 10, 4);
        let b = Rect::new(20, 10, 5, 5);
        let probs = map(32, 20, &[(a, 0.9), (b, 0.5)]);
        let regions = find_regions(&probs, 32, 20);
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].rect(), a);
        assert_eq!(regions[0].pixels, 40);
        assert!((box_score(&probs, 32, a) - 0.9).abs() < 1e-6);
        assert_eq!(regions[1].rect(), b);
        assert!((box_score(&probs, 32, b) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn box_score_counts_background_inside_the_box() {
        // A 20x20 one-pixel outline: its own pixels are all 0.9, but most of
        // its box is empty, so it is not text.
        let outline = Rect::new(2, 2, 20, 20);
        let mut probs = map(24, 24, &[(outline, 0.9)]);
        for y in 3..21 {
            for x in 3..21 {
                probs[y * 24 + x] = 0.0;
            }
        }
        let regions = find_regions(&probs, 24, 24);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].rect(), outline);
        let score = box_score(&probs, 24, outline);
        assert!((score - 0.9 * 76.0 / 400.0).abs() < 1e-5, "{score}");
        assert!(score < BOX_THRESHOLD);
    }

    #[test]
    fn diagonal_neighbours_join_one_region() {
        let probs = map(
            8,
            8,
            &[(Rect::new(1, 1, 2, 2), 0.9), (Rect::new(3, 3, 2, 2), 0.9)],
        );
        let regions = find_regions(&probs, 8, 8);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].rect(), Rect::new(1, 1, 4, 4));
    }

    #[test]
    fn threshold_is_exclusive_and_edges_are_safe() {
        // Pixels exactly at the threshold are background; regions touching
        // every border must not index out of bounds.
        let probs = map(
            4,
            3,
            &[
                (Rect::new(0, 0, 4, 3), 0.8),
                (Rect::new(1, 1, 1, 1), PIXEL_THRESHOLD),
            ],
        );
        let regions = find_regions(&probs, 4, 3);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].rect(), Rect::new(0, 0, 4, 3));
        assert_eq!(regions[0].pixels, 11);
    }

    #[test]
    fn empty_map_has_no_regions() {
        assert!(find_regions(&[0.0; 64], 8, 8).is_empty());
    }

    #[test]
    fn unclip_grows_evenly_and_clamps() {
        // 100x10: 1000 * 1.5 / 220 = 6.8 -> 7 px each side.
        assert_eq!(
            unclip(Rect::new(50, 50, 100, 10), 400, 400),
            Rect::new(43, 43, 114, 24)
        );
        // Near the corner it stops at the map edge.
        assert_eq!(
            unclip(Rect::new(2, 2, 100, 10), 105, 400),
            Rect::new(0, 0, 105, 19)
        );
    }

    #[test]
    fn map_to_source_scales_and_rounds_outwards() {
        // 960x544 map for a 1920x1080 source: x2 horizontally, ~1.985 vertically.
        let rect = map_to_source(Rect::new(10, 10, 20, 5), (960, 544), (1920, 1080));
        assert_eq!(rect.x, 20);
        assert_eq!(rect.width, 40);
        assert_eq!(rect.y, 19); // floor(19.85)
        assert_eq!(rect.bottom(), 30); // ceil(29.78)

        // Exact edges stay exact: 120 * 300 / 288 is 125, not 126.
        let rect = map_to_source(Rect::new(0, 96, 10, 24), (512, 288), (520, 300));
        assert_eq!((rect.y, rect.bottom()), (100, 125));

        // Never past the image.
        let rect = map_to_source(Rect::new(950, 540, 10, 4), (960, 544), (1919, 1079));
        assert!(rect.right() <= 1919 && rect.bottom() <= 1079);
    }
}
