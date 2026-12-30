import pytest

from utils.text_splitter import split_text

ARABIC = "هل المكتبة مفتوحة اليوم؟ نعم، حتى المساء. يغلق الباب في الثامنة! شكراً لكم."


def test_chunks_respect_the_size_and_are_pieces_of_the_text():
    text = " ".join(f"Sentence number {i} has some words." for i in range(60))
    chunks = split_text(text, chunk_size=200, overlap_size=60)
    assert all(0 < len(c) <= 200 for c in chunks)
    assert all(c in text for c in chunks)


def test_no_text_is_lost():
    text = " ".join(f"w{i}." for i in range(500))
    joined = " ".join(split_text(text, chunk_size=90, overlap_size=20))
    assert all(f"w{i}." in joined for i in range(500))


def test_overlap_repeats_the_end_of_the_previous_chunk():
    chunks = split_text("One one. Two two. Three three. Four four.", chunk_size=22, overlap_size=9)
    assert chunks[0].endswith("Two two.")
    assert chunks[1].startswith("Two two.")


def test_each_chunk_adds_new_text():
    text = " ".join("abcdefghi." for _ in range(5)) + " " + "x" * 45 + "."
    chunks = split_text(text, chunk_size=50, overlap_size=40)
    assert not any(b in a for a, b in zip(chunks, chunks[1:]) if "x" in b)
    assert chunks[-1].endswith("x.")


def test_arabic_sentences_are_not_cut_in_the_middle():
    chunks = split_text(ARABIC, chunk_size=45)
    assert chunks[0] == "هل المكتبة مفتوحة اليوم؟ نعم، حتى المساء."


def test_one_long_line_is_split():
    chunks = split_text("x" * 5000, chunk_size=500, overlap_size=50)
    assert max(len(c) for c in chunks) == 500


@pytest.mark.parametrize("text", ["", "  \n\n "])
def test_empty_text_gives_no_chunks(text):
    assert split_text(text, chunk_size=100) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_bad_sizes_are_refused(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)
