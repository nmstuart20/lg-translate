//! Reading order and paragraph grouping for axis-aligned screenshots.

use super::{Rect, TextLine};

/// Read rows top to bottom, then left to right, preserving ties.
pub fn sort_reading_order(lines: &mut [TextLine]) {
    // Overlap isn't transitive, so keep it out of the sort comparator.
    lines.sort_by_key(|line| {
        let r = line.rect;
        (r.y, r.x, r.height, r.width)
    });

    let mut start = 0;
    while start < lines.len() {
        let first = lines[start].rect;
        let mut end = start + 1;
        // Half the shorter height tolerates uneven baselines. Anchoring to
        // the first box prevents a chain of overlaps from drifting down.
        while end < lines.len() {
            let next = lines[end].rect;
            let remaining = i64::from(first.height) - i64::from(next.y - first.y);
            if 2 * remaining < i64::from(first.height.min(next.height)) {
                break;
            }
            end += 1;
        }
        lines[start..end].sort_by_key(|line| line.rect.x);
        start = end;
    }
}

/// Lines to translate together, with their combined bounds and reflowed text.
#[derive(Clone, Debug, PartialEq)]
pub struct TextBlock {
    pub rect: Rect,
    pub lines: Vec<TextLine>,
    pub text: String,
}

/// Sort a copy so callers can pass detector output in any order.
/// Blocks keep the reading order of their first lines.
pub fn group_blocks(lines: &[TextLine]) -> Vec<TextBlock> {
    let mut ordered = lines.to_vec();
    sort_reading_order(&mut ordered);

    let mut blocks: Vec<TextBlock> = Vec::new();
    for line in ordered {
        // Another column may have intervened since the last line of this block.
        let best = blocks
            .iter()
            .enumerate()
            .filter_map(|(index, block)| {
                let gap = continuation_gap(block.lines.last()?, line.rect)?;
                Some((gap, index))
            })
            .min();

        let index = match best {
            Some((_, index)) => index,
            None => {
                blocks.push(TextBlock {
                    rect: line.rect,
                    lines: Vec::new(),
                    text: String::new(),
                });
                blocks.len() - 1
            }
        };
        let block = &mut blocks[index];
        block.rect = block.rect.union(&line.rect);
        append_text(&mut block.text, line.text.trim());
        block.lines.push(line);
    }
    blocks
}

/// Fewest words on a line before the next can be its continuation.
const MIN_WRAPPED_WORDS: usize = 3;

/// Return the signed gap only for plausible wraps. Scale by height so
/// the same rules work at different screenshot resolutions.
fn continuation_gap(last: &TextLine, next: Rect) -> Option<i64> {
    let prev = last.rect;
    let h = i64::from(prev.height.max(next.height));
    let shorter = i64::from(prev.height.min(next.height));
    let gap = i64::from(next.y) - i64::from(prev.bottom());

    // Allow 25% overlap for loose OCR boxes, but less than 60% whitespace
    // to avoid crossing paragraph breaks.
    if next.y <= prev.y || 4 * gap < -h || 5 * gap >= 3 * h {
        return None;
    }
    // One line of indentation is plausible. A size change above 35%
    // usually indicates a heading or a different UI element.
    if i64::from(next.x.abs_diff(prev.x)) > h || 100 * h > 135 * shorter {
        return None;
    }
    if last
        .text
        .trim_end()
        .ends_with(['.', '!', '?', ':', ';', '…'])
    {
        return None;
    }
    // Spacing can't tell a wrapped paragraph from a stacked menu, list or
    // set of radio buttons: their items sit as close together as paragraph
    // lines. A line that wrapped is full of words, though, while each of
    // those items is a word or two.
    if last.text.split_whitespace().count() < MIN_WRAPPED_WORDS {
        return None;
    }
    Some(gap)
}

fn append_text(text: &mut String, line: &str) {
    let split_word = text
        .strip_suffix('-')
        .and_then(|prefix| prefix.chars().next_back())
        .is_some_and(char::is_alphabetic)
        && line.chars().next().is_some_and(char::is_lowercase);
    if split_word {
        text.pop();
    } else if !text.is_empty() {
        text.push(' ');
    }
    // Discretionary soft hyphens are layout hints, not part of the word.
    text.extend(line.chars().filter(|&c| c != '\u{ad}'));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(x: u32, y: u32, height: u32, text: &str) -> TextLine {
        TextLine {
            rect: Rect::new(x, y, 80, height),
            text: text.to_owned(),
            score: 0.9,
        }
    }

    #[test]
    fn empty_input() {
        sort_reading_order(&mut []);
        assert!(group_blocks(&[]).is_empty());
    }

    #[test]
    fn sorts_misaligned_rows_and_preserves_identical_boxes() {
        let mut lines = [
            line(100, 22, 12, "D"),
            line(100, 2, 12, "B"),
            line(0, 20, 12, "C"),
            line(0, 5, 12, "A"),
            line(100, 2, 12, "B2"),
        ];
        sort_reading_order(&mut lines);
        assert_eq!(lines.map(|l| l.text), ["A", "B", "B2", "C", "D"]);
    }

    #[test]
    fn half_overlap_is_measured_from_first_box() {
        let mut lines = [
            line(0, 10, 10, "next"),
            line(100, 5, 10, "left"),
            line(200, 0, 10, "right"),
        ];
        sort_reading_order(&mut lines);
        assert_eq!(lines.map(|l| l.text), ["left", "right", "next"]);
    }

    #[test]
    fn merges_paragraph_in_reading_order_and_keeps_original_lines() {
        let first = line(10, 10, 20, "  A short wrapped ");
        let second = line(6, 35, 18, " paragraph.\n");
        let blocks = group_blocks(&[second.clone(), first.clone()]);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].text, "A short wrapped paragraph.");
        assert_eq!(blocks[0].lines, [first, second]);
        assert_eq!(blocks[0].rect, Rect::new(6, 10, 84, 43));
    }

    #[test]
    fn follows_the_last_lines_indent_and_terminator() {
        let blocks = group_blocks(&[
            line(0, 0, 20, "The first line"),
            line(15, 24, 20, "of the second"),
            line(30, 48, 20, "third."),
            line(30, 72, 20, "Next"),
        ]);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].text, "The first line of the second third.");
        assert_eq!(blocks[1].text, "Next");
    }

    #[test]
    fn gap_allows_small_overlaps_but_excludes_large_spaces() {
        for (y, count) in [(14, 2), (15, 1), (31, 1), (32, 2)] {
            let blocks = group_blocks(&[line(0, 0, 20, "line number one"), line(0, y, 20, "two")]);
            assert_eq!(blocks.len(), count, "y = {y}");
        }
    }

    #[test]
    fn left_edges_must_be_within_one_height() {
        for (x, count) in [(20, 1), (21, 2)] {
            let blocks = group_blocks(&[line(0, 0, 20, "line number one"), line(x, 24, 20, "two")]);
            assert_eq!(blocks.len(), count);
        }
    }

    #[test]
    fn separates_large_headings_from_body_text() {
        for (height, count) in [(27, 1), (28, 2), (40, 2)] {
            let blocks = group_blocks(&[
                line(0, 0, height, "Some title text"),
                line(0, height, 20, "Body"),
            ]);
            assert_eq!(blocks.len(), count);
        }
    }

    #[test]
    fn terminators_end_labels_and_sentences() {
        for text in ["Name: ", "Done.\n", "Go!", "Why?", "End;", "Wait…"] {
            let blocks = group_blocks(&[line(0, 0, 20, text), line(0, 24, 20, "Next")]);
            assert_eq!(blocks.len(), 2, "{text}");
        }
    }

    #[test]
    fn interleaved_columns_wrap_independently() {
        let blocks = group_blocks(&[
            line(0, 2, 20, "Left column text"),
            line(200, 0, 20, "Right column text"),
            line(0, 26, 20, "continues here"),
            line(200, 24, 20, "goes on"),
        ]);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].text, "Left column text continues here");
        assert_eq!(blocks[1].text, "Right column text goes on");
    }

    #[test]
    fn chooses_smallest_gap_then_earliest_block() {
        for (y, expected) in [
            (3, ["A1 A2 A3", "B1 B2 B3 C"]),
            (0, ["A1 A2 A3 C", "B1 B2 B3"]),
        ] {
            let blocks = group_blocks(&[
                line(0, 0, 20, "A1 A2 A3"),
                line(30, y, 20, "B1 B2 B3"),
                line(15, 25, 20, "C"),
            ]);
            assert_eq!(blocks.len(), 2);
            assert_eq!([blocks[0].text.as_str(), blocks[1].text.as_str()], expected);
        }
    }

    #[test]
    fn rejoins_only_hyphenated_words_and_handles_unicode() {
        for (first, second, expected) in [
            (
                " Die neuen Ein\u{ad}stel- ",
                " lungen ",
                "Die neuen Einstellungen",
            ),
            ("Привет мой дорогой", "мир", "Привет мой дорогой мир"),
            ("Откройте окно настрой-", "ки", "Откройте окно настройки"),
            ("Wind aus Nord-", "West", "Wind aus Nord- West"),
            ("Die Zahl 123-", "abc", "Die Zahl 123- abc"),
        ] {
            let blocks = group_blocks(&[line(0, 0, 20, first), line(0, 24, 20, second)]);
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].text, expected);
        }
    }

    #[test]
    fn stacked_menu_items_stay_separate() {
        // Measured on an XP-style menu: 19 px pitch, boxes 15-20 px tall,
        // gaps no bigger than between paragraph lines.
        let items = [
            line(17, 7, 20, "Öffnen"),
            line(16, 27, 18, "Speichern"),
            line(18, 47, 15, "Speichern unter"),
            line(17, 67, 16, "Drucken"),
            line(17, 85, 16, "Beenden"),
        ];
        let blocks = group_blocks(&items);
        let texts: Vec<&str> = blocks.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "Öffnen",
                "Speichern",
                "Speichern unter",
                "Drucken",
                "Beenden"
            ]
        );
    }

    #[test]
    fn loosely_spaced_paragraph_still_merges() {
        // Double line spacing: an 8 px gap between 15 px boxes.
        let blocks = group_blocks(&[
            line(248, 99, 15, "Text mit doppeltem Zeilenabstand ist selten"),
            line(248, 122, 15, "aber kommt vor."),
        ]);
        assert_eq!(blocks.len(), 1);
    }
}
