"""
Lexical and stylistic metrics beyond simple readability.
"""

import re
import statistics
from collections import Counter

from processing.sentence_splitter import split_sentences


# Common English transition words
_TRANSITION_WORDS = {
    "however", "therefore", "furthermore", "moreover", "consequently",
    "nevertheless", "additionally", "thus", "hence", "meanwhile",
    "subsequently", "accordingly", "otherwise", "nonetheless", "besides",
    "similarly", "likewise", "conversely", "specifically", "notably",
    "importantly", "generally", "overall", "finally", "firstly", "secondly",
    "thirdly", "lastly", "in conclusion", "for example", "for instance",
    "in addition", "as a result", "on the other hand", "in contrast",
    "in summary", "to summarize", "in particular",
}

# Heuristic passive-voice detector: "was/were/is/are/been ... -ed"
_PASSIVE_PATTERN = re.compile(
    r"\b(was|were|is|are|been|be|being)\b[^.!?]{0,30}\b\w+ed\b",
    re.IGNORECASE,
)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())


def compute_lexical_metrics(text: str) -> dict:
    """
    Return a dict of lexical / stylistic metrics.

    Keys:
        vocab_diversity         – type-token ratio (unique / total words)
        avg_word_length         – mean character length of words
        sentence_length_variance– variance of per-sentence word counts
        repeated_ngrams         – top-5 bigrams as list of (ngram, count)
        passive_sentence_ratio  – fraction of sentences with likely passive voice
        transition_word_density – fraction of sentences containing a transition word
    """
    words = _tokenize_words(text)
    if not words:
        return {}

    sentences = split_sentences(text)
    sent_lengths = [len(s.split()) for s in sentences]

    # Type-token ratio
    vocab_diversity = round(len(set(words)) / len(words), 3)

    # Average word length
    avg_word_length = round(sum(len(w) for w in words) / len(words), 2)

    # Sentence-length variance
    sent_length_var = round(statistics.variance(sent_lengths), 2) if len(sent_lengths) > 1 else 0.0

    # Top-5 bigrams
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    top_bigrams = Counter(bigrams).most_common(5)

    # Passive sentence ratio
    passive_count = sum(1 for s in sentences if _PASSIVE_PATTERN.search(s))
    passive_ratio = round(passive_count / max(len(sentences), 1), 3)

    # Transition word density
    text_lower = text.lower()
    transition_count = sum(
        1 for s in sentences
        if any(tw in s.lower() for tw in _TRANSITION_WORDS)
    )
    transition_density = round(transition_count / max(len(sentences), 1), 3)

    return {
        "vocab_diversity": vocab_diversity,
        "avg_word_length": avg_word_length,
        "sentence_length_variance": sent_length_var,
        "repeated_ngrams": top_bigrams,
        "passive_sentence_ratio": passive_ratio,
        "transition_word_density": transition_density,
    }
