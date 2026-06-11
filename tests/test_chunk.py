"""Tests for text chunking (pure logic, no I/O)."""

from arxivlens.chunk import chunk_text


def test_short_text_returns_single_chunk():
    text = "one two three"
    assert chunk_text(text, size=10, overlap=2) == [text]


def test_long_text_is_split_into_multiple_chunks():
    words = " ".join(str(i) for i in range(100))
    chunks = chunk_text(words, size=40, overlap=10)
    assert len(chunks) > 1


def test_chunks_overlap():
    words = " ".join(str(i) for i in range(100))
    chunks = chunk_text(words, size=40, overlap=10)
    # last 10 words of chunk 0 should be the first 10 words of chunk 1
    tail = chunks[0].split()[-10:]
    head = chunks[1].split()[:10]
    assert tail == head


def test_no_words_are_lost():
    words = [str(i) for i in range(100)]
    chunks = chunk_text(" ".join(words), size=40, overlap=10)
    # every original word must appear somewhere
    seen = set()
    for c in chunks:
        seen.update(c.split())
    assert seen == set(words)
