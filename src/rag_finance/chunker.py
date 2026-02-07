import re
from typing import List


def normalize_text(text: str) -> str:
    text = text.replace("
", "
").replace("", "
")
    text = re.sub(r"[ 	]+", " ", text)
    text = re.sub(r"
{3,}", "

", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int, overlap: int, min_chars: int = 200) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_size:
        overlap = max(chunk_size - 1, 0)
    step = max(chunk_size - overlap, 1)
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size]).strip()
        if len(chunk) < min_chars:
            continue
        chunks.append(chunk)
    return chunks
