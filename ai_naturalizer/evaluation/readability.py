"""
Readability metrics using textstat.
"""

import textstat

from processing.sentence_splitter import split_sentences


def compute_readability(text: str) -> dict:
    """
    Return a dict of readability metrics for the given text.

    Keys:
        word_count              – total word count
        sentence_count          – number of sentences
        avg_sentence_length     – mean words per sentence
        flesch_reading_ease     – 0-100, higher = easier
        flesch_kincaid_grade    – US school grade level
    """
    sentences = split_sentences(text)
    words = text.split()
    word_count = len(words)
    sentence_count = max(len(sentences), 1)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(word_count / sentence_count, 1),
        "flesch_reading_ease": round(textstat.flesch_reading_ease(text), 1),
        "flesch_kincaid_grade": round(textstat.flesch_kincaid_grade(text), 1),
    }


def sentence_lengths(text: str) -> list[int]:
    """Return a list of per-sentence word counts."""
    from processing.sentence_splitter import split_sentences
    return [len(s.split()) for s in split_sentences(text)]
