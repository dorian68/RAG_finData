import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Optional

from pypdf import PdfReader

from .models import Document

SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".markdown", ".csv", ".ipynb"}


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "
".join(parts)


def _read_csv(path: Path, max_rows: Optional[int]) -> str:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            rows.append(", ".join(row))
            if max_rows is not None and i + 1 >= max_rows:
                break
    return "
".join(rows)


def _read_ipynb(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    parts = []
    for cell in data.get("cells", []):
        source = cell.get("source", [])
        if isinstance(source, list):
            source_text = "".join(source)
        else:
            source_text = str(source)
        if source_text:
            parts.append(source_text)
    return "

".join(parts)


def _get_csv_max_rows() -> Optional[int]:
    value = os.getenv("CSV_MAX_ROWS")
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".csv":
        return _read_csv(path, _get_csv_max_rows())
    if suffix == ".ipynb":
        return _read_ipynb(path)
    return _read_text(path)


def load_documents(data_dir: Path, max_files: Optional[int] = None) -> Iterable[Document]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise RuntimeError(f"DATA_DIR does not exist: {data_dir}")

    paths = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    paths.sort()

    if max_files:
        paths = paths[:max_files]

    for path in paths:
        text = _load_text(path).strip()
        if not text:
            continue
        source_id = _hash_text(text)
        rel_path = str(path.relative_to(data_dir))
        metadata = {
            "source": rel_path,
            "file_name": path.name,
            "file_type": path.suffix.lower(),
        }
        yield Document(text=text, metadata=metadata, source_id=source_id)
