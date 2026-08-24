"""
Text cleaning and paragraph splitting.
"""

import re


def clean_text(text: str) -> str:
    """
    Remove common artifacts from extracted document text:
    - Normalise line endings
    - Collapse excessive blank lines (more than 2 → 2)
    - Strip leading/trailing whitespace per line
    - Fix common encoding artefacts (smart quotes, dashes)
    """
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Fix common encoding artefacts
    replacements = {
        "\u2018": "'", "\u2019": "'",   # smart single quotes
        "\u201c": '"', "\u201d": '"',   # smart double quotes
        "\u2013": "-", "\u2014": "-",   # en/em dash
        "\u00a0": " ",                   # non-breaking space
        "\ufeff": "",                    # BOM
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    # Strip trailing whitespace on each line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse runs of 3+ blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_paragraphs(text: str) -> list[str]:
    """
    Split cleaned text into paragraphs on double newlines.
    Filters out paragraphs that are too short to be meaningful (< 20 chars).
    """
    raw = re.split(r"\n{2,}", text)
    paragraphs = []
    for p in raw:
        p = p.strip()
        # Replace single internal newlines with spaces (line-wrapped paragraphs)
        p = re.sub(r"(?<!\n)\n(?!\n)", " ", p)
        p = re.sub(r" {2,}", " ", p)
        if len(p) >= 20:
            paragraphs.append(p)
    return paragraphs
