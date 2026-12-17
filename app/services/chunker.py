from dataclasses import dataclass
import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    section_title: str | None
    char_start: int
    char_end: int
    content: str


def chunk_document(
    text: str,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[ChunkDraft]:
    """Split text along headings first, then window large sections with character offsets."""
    if not text.strip():
        return []

    sections: list[tuple[str | None, int, int]] = []
    current_heading: str | None = None
    section_start = 0
    cursor = 0

    for line in text.splitlines(keepends=True):
        match = HEADING_RE.match(line.rstrip("\r\n"))
        if match:
            if cursor > section_start and text[section_start:cursor].strip():
                sections.append((current_heading, section_start, cursor))
            current_heading = match.group(2).strip()
            section_start = cursor
        cursor += len(line)

    if cursor > section_start and text[section_start:cursor].strip():
        sections.append((current_heading, section_start, cursor))

    drafts: list[ChunkDraft] = []
    chunk_idx = 0
    step = max(1, max_chars - overlap_chars)

    for heading, sec_start, sec_end in sections:
        pos = sec_start
        while pos < sec_end:
            end = min(pos + max_chars, sec_end)

            # Prefer breaking at a paragraph or sentence boundary near the end
            if end < sec_end:
                window = text[pos:end]
                split_at = max(window.rfind("\n\n"), window.rfind(". "))
                if split_at > int(max_chars * 0.5):
                    end = pos + split_at + (2 if window[split_at : split_at + 2] == "\n\n" else 1)

            raw_slice = text[pos:end]
            stripped = raw_slice.strip()
            if stripped:
                leading_trim = len(raw_slice) - len(raw_slice.lstrip())
                trailing_trim = len(raw_slice) - len(raw_slice.rstrip())
                actual_start = pos + leading_trim
                actual_end = end - trailing_trim

                drafts.append(
                    ChunkDraft(
                        chunk_index=chunk_idx,
                        section_title=heading,
                        char_start=actual_start,
                        char_end=actual_end,
                        content=stripped,
                    )
                )
                chunk_idx += 1

            if end >= sec_end:
                break
            next_pos = end - overlap_chars
            pos = next_pos if next_pos > pos else end

    return drafts