"""Load documents from a folder into memory."""

from dataclasses import dataclass
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md"}
PDF_SUFFIX = ".pdf"
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {PDF_SUFFIX}


@dataclass
class Document:
    """A loaded document with its source path and plain text content."""

    path: Path
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Load all .txt, .md and .pdf files directly in a folder, sorted by file name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")

    documents = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = _read_pdf(path) if path.suffix.lower() == PDF_SUFFIX else _read_text(path)
        documents.append(Document(path=path, text=text))
    return documents


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    import pypdf

    reader = pypdf.PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)
