# Offline Translator (Rust)

A lightweight language translation utility (About ~300mb per language download).

## Setup

**1. Build**

```bash
cargo build --release
```

**2. Install Python transformers and torch**

You may need to create a python virtual environement.

```bash
python -m venv venv
source venv/bin/activate
pip install "transformers[sentencepiece]" protobuf
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**3. Download the models.**

One per pair you want, or `--download-model all` for every pair plus the
screenshot OCR models.

```bash
./lg-translate --download-model es-en
./lg-translate --download-model ocr    # screenshot translation (about 18 MB)
```

**4. Run it.**

```bash
./lg-translate
```

## Picking a pair

If the `--lang de-en` is passed in, the program will ask the user to select a language pair:

```text
Select a language pair:
    en-es  English -> Spanish
    de-en  German -> English
    ...

pair> de-en
```

To switch languages during run-time use the `/lang` command.

## Commands

```text
/lang <pair>    switch the active pair
                (en-es, de-en, el-en, es-en, ru-en, sv-en)
/clip           translate the image on the clipboard
/screen [secs]  capture the whole screen after secs (default 5)
/image <path>   translate a PNG, BMP or JPEG file
/help           show pairs, commands, and the palette keys
/clear          clear the terminal
/quit           exit
/exit
```

## Translating screenshots

The screenshot commands read the text in an image (offline OCR), translate it
with the active pair, and paint the translation over the original text. The
result is saved as `screenshots\<pair>-YYYYMMDD-HHMMSS.png` beside the program
and opened in the default image viewer.

- `/clip`: press Alt+PrtScn in the window to translate (it copies just that
  window to the clipboard), then type `/clip`.
- `/screen [secs]`: switch to the window within `secs` seconds (default 5);
  the whole screen is captured.
- `/image <path>`: translate an image file. Dragging a file onto the console
  window types its path.

`/clip` and `/screen` work on Windows only; `/image` works everywhere. For a
one-off translation without the prompt:

```bash
./lg-translate --lang de-en --image screenshot.png
```

Add `--no-open` to save the result without opening it.

OCR reads Latin-script (German, Spanish, Swedish, English) and Cyrillic
(Russian) text; Greek is not supported, though `el-en` still translates typed
text. It needs the PaddleOCR models in `model\ocr\` (`det.onnx`,
`latin_rec.onnx` and `eslav_rec.onnx`), which `--download-model ocr` fetches.
Each is pinned to a Hugging Face revision and checked against its SHA-256. A
busy screenshot can take around a minute on an XP-era PC.

## Offline deploy

Copy over the executable and model directory:

```text
translator\
  lg-translate.exe
  model\
    en-es\
    de-en\
    ocr\          (screenshot translation)
```

## Legacy Windows (7 and XP)

The standard Windows build needs Windows 10. Two extra builds cover older PCs:

| Package                         | Runs on                         | Target                     |
| ------------------------------- | ------------------------------- | -------------------------- |
| `lg-translate-windows-xp-x86`   | Windows XP SP3 32-bit and newer | `i686-win7-windows-msvc`   |
| `lg-translate-windows7-x64`     | Windows 7 x64 and newer         | `x86_64-win7-windows-msvc` |

The XP build needs a CPU with SSE2 (Pentium 4 / Athlon 64 or newer). Neither
legacy build can download models (they are built without the `download`
feature): download them with the standard build on a modern machine and copy
the `model` folder across. CI packages already include them.

The win7 targets are tier 3, so building them needs nightly and `rust-src`.
The `xp` feature links [VC-LTL5](https://github.com/Chuyu-Team/VC-LTL5) and
[YY-Thunks](https://github.com/Chuyu-Team/YY-Thunks) through
[thunk-rs](https://crates.io/crates/thunk-rs), which need `curl` and `7z` on
`PATH` at build time.

On Windows:

```bash
rustup toolchain install nightly --component rust-src
cargo +nightly build --release -Zbuild-std=std,panic_abort --target i686-win7-windows-msvc --no-default-features --features xp
```

From macOS or Linux (needs `cargo install cargo-xwin` and LLVM's `clang-cl`/`lld-link` on `PATH`):

```bash
tools/build-legacy.sh xp      # or: tools/build-legacy.sh win7
```

### OCR smoke test

The legacy packages also carry `spike\tract_smoke.exe` to check that
pure-Rust ONNX inference works on the target machine, using the packaged
PaddleOCR text detector:

```text
spike\tract_smoke.exe model\ocr\det.onnx
```

It should end with `SMOKE OK` and find 5 text components in its built-in test
image. Pass an image path as a second argument to try a real screenshot.
