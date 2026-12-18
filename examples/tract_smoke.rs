//! Run the PP-OCRv3 detector once, with no external image required.

use std::{env, path::PathBuf, time::Instant};

use anyhow::{ensure, Context, Result};
use image::{imageops, Rgb, RgbImage};
use tract_onnx::prelude::*;

const USAGE: &str = "Usage: tract_smoke <det.onnx> [image]";
const THRESHOLD: f32 = 0.3;
const MIN_AREA: usize = 10;
/// Text strips drawn by [`test_image`]; the detector must find each one.
const TEST_IMAGE_STRIPS: usize = 5;

fn test_image() -> RgbImage {
    // Solid rectangles rarely trigger the detector. Draw "TEST" in block
    // letters so the five text strips need no fonts or external assets.
    const TEST: [&[u8; 16]; 5] = [
        b"###.###.###.###.",
        b".#..#...#....#..",
        b".#..###.###..#..",
        b".#..#.....#..#..",
        b".#..###.###..#..",
    ];
    let mut image = RgbImage::from_pixel(640, 360, Rgb([235; 3]));
    for (x, y, scale, repeats) in [
        (48, 44, 4, 2),
        (80, 112, 3, 4),
        (390, 182, 4, 3),
        (64, 260, 3, 2),
        (310, 298, 4, 4),
    ] {
        for row in 0..5 * scale {
            for col in 0..16 * scale * repeats {
                let glyph_col = (col / scale % 16) as usize;
                if TEST[(row / scale) as usize][glyph_col] == b'#' {
                    image.put_pixel(x + col, y + row, Rgb([25; 3]));
                }
            }
        }
    }
    image
}

fn preprocess(image: RgbImage) -> Result<Tensor> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let (w, h) = image.dimensions();
    ensure!(w > 0 && h > 0, "empty input image");
    let scale = (960.0 / f64::from(w.max(h))).min(1.0);
    let aligned = |n| ((f64::from(n) * scale / 32.0).round() as u32).max(1) * 32;
    let (w, h) = (aligned(w), aligned(h));
    let resized = imageops::resize(&image, w, h, imageops::FilterType::Triangle);

    // Write normalized RGB directly into the three NCHW planes.
    let input =
        tract_ndarray::Array4::from_shape_fn((1, 3, h as usize, w as usize), |(_, c, y, x)| {
            let value = f32::from(resized.get_pixel(x as u32, y as u32)[c]) / 255.0;
            (value - MEAN[c]) / STD[c]
        });
    Ok(input.into_tensor())
}

fn count_components(mut mask: Vec<bool>, width: usize) -> usize {
    let mut stack = Vec::new();
    let mut count = 0;
    let len = mask.len();
    for start in 0..len {
        if !mask[start] {
            continue;
        }
        mask[start] = false;
        stack.push(start);
        let mut area = 0;
        while let Some(i) = stack.pop() {
            area += 1;
            // Clear on discovery so each pixel enters the stack only once.
            let mut visit = |j: usize| {
                if mask[j] {
                    mask[j] = false;
                    stack.push(j);
                }
            };
            if i % width > 0 {
                visit(i - 1);
            }
            if i % width + 1 < width {
                visit(i + 1);
            }
            if i >= width {
                visit(i - width);
            }
            if i + width < len {
                visit(i + width);
            }
        }
        if area >= MIN_AREA {
            count += 1;
        }
    }
    count
}

/// Print statistics for the probability map and return its component count.
fn report(output: &Tensor) -> Result<usize> {
    println!("Output shape: {:?}", output.shape());
    let &[1, 1, height, width] = output.shape() else {
        anyhow::bail!("expected a single [1, 1, H, W] probability map");
    };
    ensure!(width > 0 && height > 0, "empty probability map");
    let values = output.try_as_plain_ram()?.as_slice::<f32>()?;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0_f64;
    let mut mask = Vec::with_capacity(values.len());
    for &p in values {
        ensure!(p.is_finite(), "non-finite probability: {p}");
        min = min.min(p);
        max = max.max(p);
        sum += f64::from(p);
        mask.push(p > THRESHOLD);
    }
    let mean = sum / values.len() as f64;
    let pixels = mask.iter().filter(|&&on| on).count();
    let components = count_components(mask, width);
    println!("Probability: min={min:.6} max={max:.6} mean={mean:.6}");
    println!("Pixels > {THRESHOLD}: {pixels}");
    println!("4-connected components (>= {MIN_AREA} pixels): {components}");
    Ok(components)
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let model_path = args.next().context(USAGE)?;
    let image_path = args.next();
    ensure!(args.next().is_none(), USAGE);
    let builtin = image_path.is_none();
    let image = match image_path {
        Some(path) => image::open(&path)
            .with_context(|| format!("opening image {}", path.display()))?
            .into_rgb8(),
        None => test_image(),
    };
    let input = preprocess(image).context("preprocessing image")?;
    println!("Input (NCHW): {:?}", input.shape());

    let start = Instant::now();
    let model = tract_onnx::onnx()
        .model_for_path(&model_path)
        .with_context(|| format!("loading model {}", model_path.display()))?;
    println!(
        "Model load: {:.2} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );

    let start = Instant::now();
    let runnable = model
        .with_input_fact(0, f32::fact(input.shape()).into())
        .context("setting detector input shape")?
        .into_optimized()
        .context("optimizing detector")?
        .into_runnable()
        .context("making detector runnable")?;
    println!(
        "Optimize + make runnable: {:.2} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );

    let start = Instant::now();
    let outputs = runnable
        .run(tvec!(input.into()))
        .context("running detector")?;
    println!("Run: {:.2} ms", start.elapsed().as_secs_f64() * 1000.0);
    let components = report(outputs.first().context("detector returned no outputs")?)
        .context("analyzing probability map")?;
    // Only the built-in image has a known answer; a real screenshot is
    // diagnostic output for a human to judge.
    if builtin {
        ensure!(
            components == TEST_IMAGE_STRIPS,
            "expected {TEST_IMAGE_STRIPS} text components in the built-in image, found {components}"
        );
    }
    println!("SMOKE OK");
    Ok(())
}
