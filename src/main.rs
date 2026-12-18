mod download;
mod input;
mod model;
mod ocr;
mod pairs;
mod screenshot;

use anyhow::{bail, Context, Result};
use clap::Parser;
use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    time::Duration,
};

use input::{
    editor::{self, Editor, Line},
    Script,
};
use model::Translator;
use ocr::Ocr;
use pairs::PairSpec;

#[derive(Parser, Debug)]
#[command(name = "translate", version, about = "Small offline translator")]
struct Args {
    /// Directory that holds model subdirectories
    /// defaults to a "model" folder beside executable
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Download the given pair (e.g. "de-en") and exit.
    /// "ocr" fetches only the screenshot OCR models; "all" (or no value)
    /// fetches every pair and the OCR models.
    #[arg(long, value_name = "PAIR", num_args = 0..=1, default_missing_value = "all")]
    download_model: Option<String>,

    /// Language pair the cli with. Without it, the prompt asks for one.
    #[arg(long, value_name = "PAIR")]
    lang: Option<String>,

    /// Maximum number of generated tokens per input line.
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    /// Translate the text in a PNG, BMP or JPEG screenshot and exit.
    /// The result is written to the "screenshots" folder beside the executable.
    #[arg(long, value_name = "PATH", requires = "lang")]
    image: Option<PathBuf>,

    /// Don't open translated screenshots in the image viewer.
    #[arg(long)]
    no_open: bool,
}

struct Session {
    model_dir: PathBuf,
    max_tokens: usize,
    /// The active language being translated
    active: &'static PairSpec,
    /// Loaded lazily so startup only pays for the pairs actually used.
    loaded: HashMap<&'static str, Translator>,
    /// Screenshot OCR for the script last asked for, loaded on first use.
    /// One at a time: switching script swaps the ~9 MB recognizer, which is
    /// cheap next to keeping 32-bit builds' address space free for Marian.
    ocr: Option<Ocr>,
    /// Show each translated screenshot once it is written (`--no-open` off).
    open_screenshots: bool,
}

impl Session {
    fn new(
        model_dir: PathBuf,
        max_tokens: usize,
        active: &'static PairSpec,
        open_screenshots: bool,
    ) -> Self {
        Self {
            model_dir,
            max_tokens,
            active,
            loaded: HashMap::new(),
            ocr: None,
            open_screenshots,
        }
    }

    fn translator_for(&mut self, pair: &'static PairSpec) -> Result<&mut Translator> {
        if !self.loaded.contains_key(pair.id) {
            // A 32-bit process has about 2 GB of address space and each model
            // maps ~300 MB of weights, so keep only the active pair there.
            if cfg!(target_pointer_width = "32") {
                self.loaded.clear();
            }
            println!("Loading {} model...", pair.label);
            let pair_dir = self.model_dir.join(pair.id);
            let translator = Translator::load(pair, &pair_dir, self.max_tokens)?;
            self.loaded.insert(pair.id, translator);
        }

        Ok(self
            .loaded
            .get_mut(pair.id)
            .expect("translator inserted above"))
    }

    /// The OCR models for `script`, from `model/ocr/`.
    fn ocr_for(&mut self, script: Script) -> Result<&mut Ocr> {
        if self.ocr.as_ref().map(Ocr::script) != Some(script) {
            self.ocr = None; // free the old models before loading the new
                             // An unsupported script says so, rather than asking for models
                             // that would not help.
            let (rec_file, _) = ocr::recognizer_for(script)?;
            let dir = self.model_dir.join(ocr::MODEL_DIR);
            // Only the detector and this script's recognizer are loaded, so a
            // copy carrying just those still works.
            if let Some(missing) = [ocr::DET_FILE, rec_file]
                .into_iter()
                .find(|file| !dir.join(file).exists())
            {
                bail!(
                    "the screenshot OCR model {missing} is missing from {}\n\
                     Run `lg-translate --download-model ocr` to fetch it\n\
                     (or copy it there from another install).",
                    dir.display(),
                );
            }
            println!("Loading OCR models...");
            self.ocr = Some(Ocr::load(&dir, script)?);
        }
        Ok(self.ocr.as_mut().expect("OCR loaded above"))
    }
}

fn default_model_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("could not determine executable path")?;
    let parent = exe.parent().context("executable has no parent directory")?;
    Ok(parent.join("model"))
}

fn resolve_pair(id: &str) -> Result<&'static PairSpec> {
    pairs::find(id).with_context(|| {
        format!(
            "unknown language pair {id:?} (known: {})",
            pairs::ids().join(", ")
        )
    })
}

/// The pair table, flagging the active one and anything still missing from
/// disk. Shown both when choosing a pair and by `/help`.
fn print_pairs(model_dir: &Path, active: Option<&PairSpec>) {
    for pair in pairs::all() {
        let marker = match active {
            Some(active) if active.id == pair.id => "*",
            _ => " ",
        };
        let state = if download::is_ready(pair, model_dir) {
            ""
        } else {
            "  (not downloaded)"
        };
        println!("  {marker} {:<6} {}{state}", pair.id, pair.label);
    }
    if !download::ocr_ready(model_dir) {
        println!("  Screenshot OCR models not downloaded (--download-model ocr).");
    }
}

/// Ask user which language pair to use if no pair was passed as an argument
fn select_pair(editor: &mut Editor, model_dir: &Path) -> Result<Option<&'static PairSpec>> {
    println!();
    println!("lg-translator");
    println!();
    println!("Select a language pair:");
    print_pairs(model_dir, None);
    println!();

    loop {
        // Latin, so this reads as a plain prompt -- the palette belongs to the
        // pair being chosen here, which is not known yet.
        let line = match editor.read_line("pair> ", Script::Latin)? {
            Line::Text(line) => line,
            Line::Eof | Line::Interrupted => {
                println!();
                return Ok(None);
            }
        };

        match line.trim() {
            "" => continue,
            "/quit" | "/exit" => return Ok(None),
            id => match pairs::find(id) {
                Some(pair) => return Ok(Some(pair)),
                None => eprintln!("unknown pair {id:?} (known: {})", pairs::ids().join(", ")),
            },
        }
    }
}

fn print_banner(session: &Session) {
    println!();
    println!("lg-translator");
    println!("{}", session.active.label);
    if editor::palette_available(session.active.script) {
        println!("Press Up or Down to browse the alphabet and pick letters.");
    }
    println!("Enter one line at a time. Press Ctrl-C to exit.");
    println!("Commands: /lang  /clip  /screen  /image  /help  /clear  /quit");
    println!();
}

fn print_help(session: &Session) {
    println!("Type a line and press Enter to translate it.");
    println!();
    println!("Every line goes to the active pair (*), whatever it is written in.");
    println!("Switch pairs with /lang before typing in another language.");
    println!();

    println!("Pairs:");
    print_pairs(&session.model_dir, Some(session.active));
    println!();

    println!("/lang <pair>    switch the active pair");
    println!("/clip           translate the image on the clipboard");
    println!("                (press Alt+PrtScn in a window to copy it first)");
    println!(
        "/screen [secs]  capture the whole screen after secs (default {DEFAULT_SCREEN_DELAY})"
    );
    println!("/image <path>   translate a PNG, BMP or JPEG file");
    println!("/clear          clear the terminal");
    println!("/quit           exit");
    println!("Ctrl-C          exit immediately");
    println!();

    println!(
        "Translated screenshots are saved in the \"{}\" folder",
        screenshot::OUTPUT_DIR
    );
    println!("beside the program and opened in the image viewer.");
    println!();

    if editor::palette_available(session.active.script) {
        println!("Picking letters:");
        println!("  Up or Down     open the alphabet under the prompt");
        println!("  arrow keys     move the highlight around it");
        println!("  Enter          insert the highlighted letter");
        println!("  Esc            close it, giving Enter back to the prompt");
        println!("  typing         also closes it, so commands still work");
        println!();
    }
}

fn clear_screen() -> Result<()> {
    // crossterm rather than a raw ANSI sequence: the Windows 7 / XP console
    // does not understand ANSI, and crossterm falls back to the console API.
    crossterm::execute!(
        io::stdout(),
        crossterm::terminal::Clear(crossterm::terminal::ClearType::All),
        crossterm::cursor::MoveTo(0, 0)
    )?;
    Ok(())
}

fn set_lang(session: &mut Session, arg: &str) {
    match pairs::find(arg) {
        Some(pair) => {
            session.active = pair;
            println!("Active pair: {}\n", pair.label);
        }
        None => eprintln!(
            "unknown pair {arg:?} (known: {})\n",
            pairs::ids().join(", ")
        ),
    }
}

fn handle_line(session: &mut Session, line: &str) {
    let pair = session.active;

    match session.translator_for(pair) {
        Ok(translator) => match translator.translate(line) {
            Ok(translated) => println!("{translated}\n"),
            Err(err) => eprintln!("translation error: {err:#}\n"),
        },
        Err(err) => eprintln!("could not load {}: {err:#}\n", pair.label),
    }
}

/// Seconds `/screen` waits by default, to switch to the window to capture.
const DEFAULT_SCREEN_DELAY: u64 = 5;

/// Where a screenshot to translate comes from.
enum Shot {
    Clipboard,
    Screen(Duration),
    File(PathBuf),
}

/// Translate a screenshot with the active pair, save it and (unless
/// `--no-open`) show it. Returns where it was saved.
fn translate_screenshot(session: &mut Session, shot: Shot) -> Result<PathBuf> {
    if !cfg!(windows) && !matches!(shot, Shot::File(_)) {
        bail!("capture is Windows-only; use /image with an image file instead");
    }
    // Models first: loading can take a while on an old PC, and should not
    // eat into the `/screen` countdown or follow a capture it then rejects.
    screenshot::prepare(session)?;

    let image = match shot {
        Shot::Clipboard => screenshot::capture::from_clipboard()?,
        Shot::Screen(delay) => {
            println!(
                "Switch to the window to translate. Capturing the screen in {} s...",
                delay.as_secs()
            );
            screenshot::capture::screen(delay)?
        }
        Shot::File(path) => screenshot::load_image(&path)
            .with_context(|| format!("could not read the image {}", path.display()))?,
    };

    let translated = screenshot::translate_image(session, &image)?;
    let path = screenshot::save(&translated, session.active.id)?;
    println!("Saved {}", path.display());
    if session.open_screenshots {
        if let Err(err) = screenshot::open(&path) {
            eprintln!("could not open it: {err:#}");
        }
    }
    Ok(path)
}

/// Parse a REPL screenshot command's argument into a [`Shot`], or `None`
/// after printing its usage.
fn parse_shot(command: &str, arg: &str) -> Option<Shot> {
    match command {
        "/clip" if arg.is_empty() => Some(Shot::Clipboard),
        "/clip" => {
            println!("usage: /clip   (press Alt+PrtScn in a window first)\n");
            None
        }
        "/screen" if arg.is_empty() => {
            Some(Shot::Screen(Duration::from_secs(DEFAULT_SCREEN_DELAY)))
        }
        "/screen" => match arg.parse::<u64>() {
            Ok(secs) if secs <= 600 => Some(Shot::Screen(Duration::from_secs(secs))),
            _ => {
                println!("usage: /screen [secs]   (0 to 600, default {DEFAULT_SCREEN_DELAY})\n");
                None
            }
        },
        // Dragging a file onto the Windows console types its path in quotes.
        "/image" if !arg.trim_matches('"').is_empty() => {
            Some(Shot::File(PathBuf::from(arg.trim_matches('"'))))
        }
        "/image" => {
            println!("usage: /image <path>   (a PNG, BMP or JPEG file)\n");
            None
        }
        _ => None,
    }
}

fn repl(
    model_dir: PathBuf,
    max_tokens: usize,
    lang: Option<&'static PairSpec>,
    open_screenshots: bool,
) -> Result<()> {
    let mut editor = Editor::new();

    let active = match lang {
        Some(pair) => pair,
        None => match select_pair(&mut editor, &model_dir)? {
            Some(pair) => pair,
            // Gave up at the selection prompt; nothing was loaded.
            None => return Ok(()),
        },
    };

    let mut session = Session::new(model_dir, max_tokens, active, open_screenshots);
    print_banner(&session);

    loop {
        // The palette follows the active pair, since that is the script the
        // next line is expected to be in.
        let line = match editor.read_line("> ", session.active.script)? {
            Line::Text(line) => line,
            // EOF also exits cleanly (e.g. Ctrl-Z then Enter on Windows).
            Line::Eof | Line::Interrupted => {
                println!();
                break;
            }
        };

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        let (command, arg) = match input.split_once(char::is_whitespace) {
            Some((command, rest)) => (command, rest.trim()),
            None => (input, ""),
        };

        match command {
            "/quit" | "/exit" => break,
            "/help" => print_help(&session),
            "/clear" => {
                clear_screen()?;
                print_banner(&session);
            }
            "/lang" if !arg.is_empty() => set_lang(&mut session, arg),
            "/lang" => println!("usage: /lang <pair>   (see /help)\n"),
            "/clip" | "/screen" | "/image" => {
                if let Some(shot) = parse_shot(command, arg) {
                    match translate_screenshot(&mut session, shot) {
                        Ok(_) => println!(),
                        Err(err) => eprintln!("screenshot: {err:#}\n"),
                    }
                }
            }
            _ => handle_line(&mut session, input),
        }
    }

    Ok(())
}

/// `--download-model`: a pair id, `ocr`, or `all` for every pair plus OCR.
fn download_pairs(selector: &str, model_dir: &Path) -> Result<()> {
    let want_ocr = selector == "all" || selector.eq_ignore_ascii_case("ocr");
    let selected: Vec<&'static PairSpec> = if selector == "all" {
        pairs::all().iter().collect()
    } else if want_ocr {
        Vec::new()
    } else {
        vec![resolve_pair(selector).context("pass \"ocr\" for the screenshot OCR models")?]
    };

    let mut failed: Vec<&str> = Vec::new();

    for pair in &selected {
        if let Err(err) = download::download(pair, model_dir) {
            eprintln!("{}: {err:#}\n", pair.label);
            failed.push(pair.id);
        }
    }

    if want_ocr {
        if let Err(err) = download::download_ocr(model_dir) {
            eprintln!("Screenshot OCR: {err:#}\n");
            failed.push("ocr");
        }
    }

    let mut ready: Vec<&str> = selected
        .iter()
        .filter(|pair| download::is_ready(pair, model_dir))
        .map(|pair| pair.id)
        .collect();
    if want_ocr && download::ocr_ready(model_dir) {
        ready.push("ocr");
    }

    if !ready.is_empty() {
        println!("Ready to use: {}", ready.join(", "));
    }

    if failed.is_empty() {
        println!("Model download complete.");
        return Ok(());
    }

    bail!("could not finish setting up: {}", failed.join(", "))
}

fn main() -> Result<()> {
    let args = Args::parse();

    let model_dir = match args.model_dir {
        Some(path) => path,
        None => default_model_dir()?,
    };

    if let Some(selector) = args.download_model {
        return download_pairs(&selector, &model_dir);
    }

    let lang = args.lang.as_deref().map(resolve_pair).transpose()?;

    if let Some(path) = args.image {
        // clap enforces `requires = "lang"`.
        let pair = lang.context("--image needs --lang")?;
        let mut session = Session::new(model_dir, args.max_tokens, pair, !args.no_open);
        translate_screenshot(&mut session, Shot::File(path))?;
        return Ok(());
    }

    repl(model_dir, args.max_tokens, lang, !args.no_open)
}
