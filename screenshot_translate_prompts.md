 Screenshot translation for lg-translate (Windows 7 + 32-bit Windows XP)

 Context

 lg-translate translates typed text offline with Marian models (Candle). The new need is translating a whole application screenshot, running
 offline on the old Windows 7 and 32-bit XP PCs themselves. Source text will be Russian (Cyrillic) or German/Spanish/Swedish (Latin). The
 output is a copy of the screenshot with each text block painted over by its English translation, opened in the default image viewer.

 Two gaps today:
 1. Platform. Release builds use x86_64-pc-windows-msvc, which needs Windows 10+ (Rust 1.78+). Windows 7 has tier-3 targets
    (i686-win7-windows-msvc / x86_64-win7-windows-msvc, installed here; they need nightly with -Zbuild-std). XP has no Rust target. The
    working route is the win7 i686 target plus thunk-rs, which links VC-LTL5 and YY-Thunks to backfill the Vista+ APIs and set subsystem
    5.01.
 2. OCR. Nothing in the app reads images. Windows' own OCR is Win10-only and ONNX Runtime (ort) does not run on XP. So inference has to be
    pure Rust: tract-onnx running PaddleOCR ONNX models: the PP-OCRv3 detector (2.4 MB) plus the PP-OCRv5 mobile Latin and eslav
    (East Slavic) recognizers (about 8 MB each).
    Phase 1 started on the v3 recognizers, but the v3 Cyrillic one misread most small-font Russian text. The v5 ones load in tract
    unchanged, are a little faster, and read both test dialogs exactly.

 Phase 0: platform spike (do first; it decides feasibility)

 Build the unchanged CLI for i686-win7-windows-msvc + thunk and run --lang de-en on an XP VM and a Win7 VM.
 - Command: cargo +nightly build --release -Zbuild-std=std,panic_abort --target i686-win7-windows-msvc --features xp.
 - build.rs: under cfg(feature = "xp") on Windows targets, call thunk::thunk() (build-dep thunk-rs, default xp feature). It needs
   VC_LTL/YY_THUNKS env vars or curl+7z on PATH.
 - Likely fixes to try if it fails:
   - tokenizers = { default-features = false, features = ["fancy-regex"] } drops the onig C build and the esaxx C++ build.
   - Gate ureq/rustls behind a new default download cargo feature and build legacy packages without it. Downloading and conversion happen on
     a modern machine anyway (they need Python), and XP's TLS stack is a liability.
   - Confirm Candle/gemm compile for 32-bit x86 (they use runtime SIMD dispatch; SSE2 is the baseline, so Pentium 4 or newer).
 - Then add a tiny tract smoke test: load the det model and run one image on XP.
 - Stop and report if Candle or tract cannot run on XP. The fallback (bundling an XP-era tesseract.exe) would be a different plan.

 Phase 1: OCR module (src/ocr/)

 - src/ocr/mod.rs: Ocr::load(model_dir, Script) -> Result<Ocr> and Ocr::read(&RgbImage) -> Vec<TextLine { rect, text, score }>. Script
   mapping: Latin -> latin rec, Cyrillic -> eslav rec. Both character sets are compiled in (src/ocr/dict/), since upstream ships them only
   inside inference.yml. Greek -> clear error ("screenshot OCR does not support Greek"); el-en keeps working
   for typed text.
 - src/ocr/detect.rs (DB detector):
   - Resize so the long side is at most 960 and both sides are multiples of 32, then apply ImageNet mean/std.
   - Run, threshold the probability map at 0.3 and find connected components with our own flood fill (no OpenCV).
   - Use axis-aligned rects (screenshots are not rotated), unclip each by about 1.5x the box height ratio, drop boxes under 3 px high, and
     map back to source coordinates.
 - src/ocr/recognize.rs:
   - Crop each rect, resize to height 48 with proportional width (cap 1280) and normalize to [-1, 1].
   - Run, then CTC greedy decode against the character set (index 0 = blank, last = space). Drop lines with a mean score under about 0.5.
 - src/ocr/layout.rs: pure functions, unit tested.
   - Sort lines into reading order.
   - Merge consecutive lines into a block when the vertical gap is under 0.6x line height, the left edges are within 1x height, the heights
     are similar, and the previous line does not end with a terminator.
   - Keep single UI labels as their own blocks.
 - Cache loaded tract models in Session, alongside loaded translators in src/main.rs.

 Phase 2: screenshot pipeline (src/screenshot/)

 - capture.rs, #[cfg(windows)] via windows-sys (XP-safe APIs only):
   - from_clipboard(): OpenClipboard + GetClipboardData(CF_DIB), then parse BITMAPINFOHEADER (24/32 bpp, bottom-up).
   - screen(delay): sleep, then GetDC(NULL) + BitBlt of the virtual screen into a DIB section.
   - Non-Windows builds bail ("capture is Windows-only"), but image files still work there for development.
 - render.rs:
   - For each block, fill its rect with the median colour of the rect's border pixels.
   - Pick black or white text by luminance contrast.
   - Draw the translation with ab_glyph, word-wrapped to the rect width. Shrink from the source line height down to a minimum of 9 px to fit;
     if it still doesn't fit, let it run past the bottom.
   - Embed DejaVu Sans (permissive licence, Latin + Cyrillic + Greek) with include_bytes!, so output is the same on every machine.
 - mod.rs: translate_image(session, image) -> Result<RgbImage>.
   - Pipeline: OCR, layout, then translate each block via existing Session::translator_for + Translator::translate (src/model.rs:75, which
     already splits sentences).
   - Use a HashMap<String, String> cache, since UI strings repeat. Skip blocks with no letters.
   - Print progress (OCR... 41 lines, Translating 12/30), because old CPUs will take tens of seconds.
 - Output: write screenshots/<pair>-YYYYMMDD-HHMMSS.png beside the exe (same resolution as default_model_dir, src/main.rs:77), then
   ShellExecuteW(.., "open", ..). On XP that opens Windows Picture and Fax Viewer. Add a --no-open flag.

 Phase 3: CLI wiring (src/main.rs)

 - New REPL commands (dispatch in repl, src/main.rs:250):
   - /clip: translate the clipboard image. The workflow is: press Alt+PrtScn in the target app to copy just that window, then type /clip.
   - /screen [secs]: wait (default 5 s) so the user can switch windows, then capture the full screen.
   - /image <path>: translate a PNG/BMP/JPEG file.
 - New arg --image <path> (requires --lang) for one-shot, non-interactive use.
 - Update print_banner, print_help and the README command list.

 Phase 4: models + download (src/download.rs, src/pairs.rs)

 - Add an OCR asset table in src/pairs.rs with three ONNX files, each pinned to a Hugging Face revision plus a SHA-256:
   - det.onnx: deepghs/paddleocr @ e7bd63d9c674c96bd4fdab435af0efb383919c18, det/en_PP-OCRv3_det/model.onnx
     sha256 69d10a2f151e0561e7e6c948ff0207a5fb84789fa6a4591d1d08138e3d82f1f9
   - latin_rec.onnx: PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx @ 89d3a50e2c27e2e7cceeab0e944c25c807d5db4f, inference.onnx
     sha256 7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498
   - eslav_rec.onnx: PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx @ 9a32171fc5718746875e1a261818884517975013, inference.onnx
     sha256 b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd
   No dict files to fetch: they are compiled in.
 - Save them under model/ocr/. They are plain ONNX, so no Python conversion is needed. Reuse fetch_as (src/download.rs:107), which already
   does atomic .part and rename.
 - --download-model ocr fetches only these; all includes them. Add ocr_ready() next to is_ready (src/download.rs:225).

 Dependencies (Cargo.toml)

 - tract-onnx
 - image (default-features = false, features png, bmp, jpeg)
 - ab_glyph
 - [target.'cfg(windows)'.dependencies] windows-sys (features: Win32_System_DataExchange, Win32_Graphics_Gdi, Win32_UI_Shell,
   Win32_System_Memory)
 - build-dep thunk-rs (optional, behind feature xp)
 - Features: default = ["download"], download = ["dep:ureq"], xp = ["dep:thunk-rs"].

 CI (.github/workflows/offline-packages.yml)

 Add matrix rows on windows-latest using nightly + rust-src:
 - i686-win7-windows-msvc --features xp --no-default-features produces lg-translate-windows-xp-x86.zip.
 - x86_64-win7-windows-msvc --no-default-features produces lg-translate-windows7-x64.zip.

 The models are downloaded by the existing native x64 build step, then copied into every package, now including model/ocr/. Add ru-en / sv-en
 / es-en if they should ship.

 Verification

 - cargo test: new unit tests for CTC decode, connected components and box mapping, layout merging (lines into blocks), text wrapping and
   fit, and DIB header parsing. Use a fixture BMP.
 - Golden test (ignored by default; needs models): run --image tests/fixtures/ru_dialog.png --lang ru-en --no-open and assert the OCR finds
   the expected Cyrillic strings.
 - Manual run on macOS: cargo run -- --lang de-en --image <german screenshot>.png and inspect the PNG.
 - On real or VM Windows XP SP3 32-bit and Windows 7 (x86 + x64) with the CI zip:
   - Run /clip after Alt+PrtScn on a Russian app and a German app, plus /screen 5.
   - Check the image opens and the console shows no ANSI garbage (clear_screen and the download progress use raw ANSI; switch them to
     crossterm commands, which fall back to the WinAPI console).
   - Note the timings on the slowest target machine.

 Known risks

 - XP builds are best-effort by thunk-rs's own admission, which is why Phase 0 comes first.
 - 32-bit address space: one Marian model (about 300 MB, mmapped) plus OCR (about 20 MB) fits, but keep only the active pair loaded on 32-bit
   builds.
 - Speed on XP-era CPUs may be about 1 minute per busy screenshot.