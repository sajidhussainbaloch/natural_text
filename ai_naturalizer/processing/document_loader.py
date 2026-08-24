"""
Document loader: reads .txt, .docx, and .pdf files into plain strings.
"""

from pathlib import Path


def load_txt(path: str | Path) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def load_docx(path: str | Path) -> str:
    try:
        from docx import Document
    except ImportError as e:
        raise ImportError("python-docx is required: pip install python-docx") from e

    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def load_pdf(path: str | Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ImportError("pypdf is required: pip install pypdf") from e

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)


def load_text(source: str | Path) -> str:
    """
    Dispatch by file extension.
    If *source* is a plain string (not an existing file path), return it as-is.
    """
    path = Path(source)
    if not path.exists():
        # Treat as raw text already in memory
        return str(source)

    ext = path.suffix.lower()
    if ext == ".txt":
        return load_txt(path)
    elif ext == ".docx":
        return load_docx(path)
    elif ext == ".pdf":
        return load_pdf(path)
    else:
        # Fallback: try reading as UTF-8 text
        return load_txt(path)
