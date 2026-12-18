//! Repair mixed Latin and Cyrillic words from PP-OCRv5's eslav recognizer.

/// Use unambiguous letters to choose a script, preserving case and separators.
/// In a Cyrillic line, ambiguous words default to Cyrillic except for short
/// acronyms. This means "Сoру" becomes "Сору" even when "Copy" was intended.
pub fn fix_homoglyphs(line: &str) -> String {
    if !line.chars().any(is_cyrillic_letter) {
        return line.to_owned();
    }

    let mut result = String::with_capacity(line.len());
    // Keep separators attached. Only letters vote, and all other characters
    // pass through verbatim, including repeated or non-ASCII whitespace.
    for token in line.split_inclusive(char::is_whitespace) {
        if has_internal_marker(token) {
            push_fixed(&mut result, token);
        } else {
            for run in token.split_inclusive(|c: char| !c.is_alphabetic()) {
                push_fixed(&mut result, run);
            }
        }
    }
    result
}

fn has_internal_marker(token: &str) -> bool {
    // Look between the outermost alphanumerics so adjacent markers in
    // C:\Windows count, but a period at the end of a sentence doesn't.
    let mut inner = token.trim_matches(|c: char| !c.is_alphanumeric()).chars();
    inner.next();
    inner.next_back();
    inner.any(|c| matches!(c, '.' | '/' | '\\' | '@' | '_' | ':') || c.is_numeric())
}

fn is_cyrillic_letter(c: char) -> bool {
    ('\u{0400}'..='\u{04ff}').contains(&c) && c.is_alphabetic()
}

// Called only for alphabetic characters. Keep unrelated scripts from
// supplying Latin evidence, including Greek letters in technical text.
fn is_latin_letter(c: char) -> bool {
    matches!(c as u32,
        0x41..=0x5A | 0x61..=0x7A | 0xAA | 0xBA | 0xC0..=0x2B8 | 0x2E0..=0x2E4 |
        0x1D00..=0x1D25 | 0x1D2C..=0x1D5C | 0x1D62..=0x1D65 | 0x1D6B..=0x1D77 |
        0x1D79..=0x1DBE | 0x1E00..=0x1EFF | 0x2071 | 0x207F | 0x2090..=0x209C |
        0x212A..=0x212B | 0x2132 | 0x214E | 0x2160..=0x2188 | 0x2C60..=0x2C7F |
        0xA722..=0xA787 | 0xA78B..=0xA7FF | 0xAB30..=0xAB5A |
        0xAB5C..=0xAB64 | 0xAB66..=0xAB69 | 0xFB00..=0xFB06 | 0xFF21..=0xFF3A |
        0xFF41..=0xFF5A | 0x10780..=0x107BA | 0x1DF00..=0x1DF2A
    )
}

fn homoglyphs(c: char) -> Option<(char, char)> {
    const PAIRS: &[(char, char)] = &[
        ('A', 'А'),
        ('a', 'а'),
        ('B', 'В'),
        ('C', 'С'),
        ('c', 'с'),
        ('E', 'Е'),
        ('e', 'е'),
        ('H', 'Н'),
        ('K', 'К'),
        ('k', 'к'),
        ('M', 'М'),
        ('O', 'О'),
        ('o', 'о'),
        ('P', 'Р'),
        ('p', 'р'),
        ('T', 'Т'),
        ('X', 'Х'),
        ('x', 'х'),
        ('y', 'у'),
        ('Y', 'У'),
    ];
    PAIRS
        .iter()
        .copied()
        .find(|&(latin, cyrillic)| c == latin || c == cyrillic)
}

fn push_fixed(result: &mut String, text: &str) {
    let mut has_latin = false;
    let mut has_cyrillic = false;
    let mut letters = 0usize;
    let mut uppercase = true;
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        letters += 1;
        uppercase &= c.is_uppercase();
        if homoglyphs(c).is_none() {
            has_latin |= is_latin_letter(c);
            has_cyrillic |= is_cyrillic_letter(c);
        }
    }

    let use_latin = match (has_latin, has_cyrillic) {
        (true, true) => {
            result.push_str(text);
            return;
        }
        (true, false) => true,
        (false, true) => false,
        (false, false) => uppercase && (2..=4).contains(&letters),
    };

    result.extend(text.chars().map(|c| match homoglyphs(c) {
        Some((latin, _)) if use_latin => latin,
        Some((_, cyrillic)) => cyrillic,
        None => c,
    }));
}

#[cfg(test)]
mod tests {
    use super::fix_homoglyphs;

    fn check(input: &str, expected: &str) {
        let fixed = fix_homoglyphs(input);
        assert_eq!(fixed, expected, "input {input:?}");
        assert_eq!(fix_homoglyphs(&fixed), fixed, "second pass on {input:?}");
    }

    #[test]
    fn real_eslav_outputs() {
        check(
            "Нажмите Сoру или Рaste в меню Excel.",
            "Нажмите Сору или Paste в меню Excel.",
        );
        check(
            "Файл setuр.ехе не найден в папке C:Windows.",
            "Файл setup.exe не найден в папке C:Windows.",
        );
        check(
            "Ошибка НTТР 404: страница не найдена",
            "Ошибка HTTP 404: страница не найдена",
        );
        check(
            "Bерсия Microsoft Office 2003 SP3",
            "Версия Microsoft Office 2003 SP3",
        );
        for line in ["Сетевое окружение", "В корзину", "ок", "Справка"]
        {
            check(line, line);
        }
    }

    #[test]
    fn requires_a_cyrillic_letter() {
        for line in [
            "",
            "He CeTe",
            "Copy Paste",
            "OK",
            "setup.exe v2.1",
            "He \u{0482}",
        ] {
            check(line, line);
        }
    }

    #[test]
    fn handles_internal_markers() {
        for line in ["Пишите на user@mail.ru", r"Откройте C:\Windows\setup.exe"] {
            check(line, line);
        }
        check(
            r"Файл «setuр.ехе» u/ехе u\ехе u@ехе u_ехе u:ехе u2ехе",
            r"Файл «setup.exe» u/exe u\exe u@exe u_exe u:exe u2exe",
        );
        check(
            "Я https://ехе.ru О.К. б_He б_Рaste",
            "Я https://exe.ru O.K. б_Не б_Рaste",
        );
    }

    #[test]
    fn preserves_separators_and_case() {
        check(
            "  «He»-Рaste…\tBерсия\u{2003}He:\r\n🙂OтMEHA!",
            "  «Не»-Paste…\tВерсия\u{2003}Не:\r\n🙂ОтМЕНА!",
        );
        check("Тsб", "Тsб");
    }

    #[test]
    fn only_short_uppercase_runs_default_to_latin() {
        check("Нажмите ОК", "Нажмите OK");
        check(
            "Я B ok Ок АВС НТТР АВСЕК USB PC CPU SP",
            "Я В ок Ок ABC HTTP АВСЕК USB PC CPU SP",
        );
    }

    #[test]
    fn recognizes_unambiguous_letters() {
        check("Відкрити файл", "Відкрити файл");
        check("Aі Aї Aє Aґ Aё", "Аі Аї Ає Аґ Аё");
        check("sАі sАї sАє sАґ sАё", "sАі sАї sАє sАґ sАё");
        check("bА nА üА ßА", "bA nA üA ßA");
    }

    #[test]
    fn maps_every_pair_both_ways() {
        check("Я AaBCcEeHKkMOoPpTXxyY", "Я АаВСсЕеНКкМОоРрТХхуУ");
        check("zАаВСсЕеНКкМОоРрТХхуУ", "zAaBCcEeHKkMOoPpTXxyY");
    }
}
