import re
from typing import List, Tuple

# Sentence ends for Latin and Arabic text, or an empty line
_SENTENCE_BREAK = re.compile(r'(?<=[.!?؟؛])\s+|\n\s*\n')
_LINE_BREAK = re.compile(r'\n')
_WORD_BREAK = re.compile(r'\s+')

Span = Tuple[int, int]


def _cut(text: str, span: Span, pattern: re.Pattern) -> List[Span]:
    spans, start = [], span[0]
    for match in pattern.finditer(text, span[0], span[1]):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, span[1]))
    return [s for s in spans if text[s[0]:s[1]].strip()]


def _units(text: str, max_size: int) -> List[Span]:
    """Sentences; a sentence that is too long is cut by lines, then words, then characters."""
    spans = [(0, len(text))]
    for pattern in (_SENTENCE_BREAK, _LINE_BREAK, _WORD_BREAK):
        cut = []
        for span in spans:
            fits = pattern is not _SENTENCE_BREAK and span[1] - span[0] <= max_size
            cut.extend([span] if fits else _cut(text, span, pattern))
        spans = cut

    return [
        (start, min(start + max_size, span[1]))
        for span in spans
        for start in range(span[0], span[1], max_size)
    ]


def split_text(text: str, chunk_size: int, overlap_size: int = 0) -> List[str]:
    """
    Pack whole sentences into chunks of at most chunk_size characters.
    Each chunk repeats up to overlap_size characters of the one before it,
    also in whole sentences. Every chunk is an exact piece of the text.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap_size < chunk_size:
        raise ValueError("overlap_size must be between 0 and chunk_size")

    units = _units(text, chunk_size)
    chunks = []
    first = 0

    while first < len(units):
        after = first + 1
        while after < len(units) and units[after][1] - units[first][0] <= chunk_size:
            after += 1

        chunks.append(text[units[first][0]:units[after - 1][1]].strip())

        if after == len(units):
            break

        # Step back for the overlap, but only while the next new unit still fits
        start = after
        while (start - 1 > first
               and units[after - 1][1] - units[start - 1][0] <= overlap_size
               and units[after][1] - units[start - 1][0] <= chunk_size):
            start -= 1
        first = start

    return chunks
