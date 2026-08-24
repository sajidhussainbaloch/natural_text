"""
Sentence splitting using NLTK punkt tokenizer.
"""

import nltk


def _ensure_punkt() -> None:
    """Download the punkt tokenizer data if not already present."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def split_sentences(paragraph: str) -> list[str]:
    """Return a list of sentences from a paragraph string."""
    _ensure_punkt()
    return nltk.sent_tokenize(paragraph)


def merge_short_sentences(sentences: list[str], min_words: int = 5) -> list[str]:
    """
    Merge sentences shorter than *min_words* words into the previous sentence.
    This prevents the LLM from rewriting trivially short fragments in isolation.
    """
    if not sentences:
        return sentences

    merged: list[str] = [sentences[0]]
    for sent in sentences[1:]:
        if len(sent.split()) < min_words:
            merged[-1] = merged[-1].rstrip() + " " + sent.strip()
        else:
            merged.append(sent)
    return merged
