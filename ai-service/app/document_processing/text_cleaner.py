import re
import unicodedata

_HYPHEN_BREAK_RE = re.compile(r"(\w+)-\n(\w+)")
_SPACES_RE = re.compile(r"[ \t]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """
    Normalizes and cleans raw extracted text while preserving semantic structure.
    """
    if not text:
        return ""

    # Normalize unicode characters (NFKC) and line endings first
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin hyphenated line-breaks (e.g., 'archi-\ntecture' -> 'architecture')
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    # Replace multiple spaces with a single space
    text = _SPACES_RE.sub(" ", text)

    # Collapse 3 or more newlines into 2
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)

    # Strip leading/trailing whitespace per line
    return "\n".join(line.strip() for line in text.split("\n")).strip()
