from pathlib import Path

import pytest

from rag_from_scratch.loading import load_documents


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Write a minimal single-page PDF with the given text, built by hand so the
    test does not depend on a PDF authoring library."""
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
    ]
    stream = f"BT /F1 24 Tf 10 100 Td ({text}) Tj ET".encode()
    objects.append(b"<</Length %d>>\nstream\n%s\nendstream" % (len(stream), stream))
    objects.append(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")

    body = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += b"%d 0 obj\n" % i
        body += obj
        body += b"\nendobj\n"

    xref_pos = len(body)
    count = len(objects) + 1
    body += b"xref\n0 %d\n0000000000 65535 f \n" % count
    for offset in offsets[1:]:
        body += b"%010d 00000 n \n" % offset
    body += b"trailer\n<</Size %d/Root 1 0 R>>\n" % count
    body += b"startxref\n%d\n%%%%EOF" % xref_pos

    path.write_bytes(bytes(body))


def test_loads_txt_and_md_files(tmp_path):
    (tmp_path / "terms.txt").write_text("redemption terms", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# notes\nsome fees", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert [doc.path.name for doc in documents] == ["notes.md", "terms.txt"]
    assert documents[0].text == "# notes\nsome fees"
    assert documents[1].text == "redemption terms"


def test_loads_pdf_file(tmp_path):
    pytest.importorskip("pypdf")

    _write_minimal_pdf(tmp_path / "report.pdf", "hello pdf")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].text.strip() == "hello pdf"


def test_ignores_unsupported_files_and_subfolders(tmp_path):
    (tmp_path / "data.csv").write_text("a,b", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("nested", encoding="utf-8")
    (tmp_path / "doc.txt").write_text("top level", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert [doc.path.name for doc in documents] == ["doc.txt"]


def test_raises_for_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "does_not_exist")
