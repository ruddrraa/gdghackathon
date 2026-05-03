import io
import os
import uuid
import fitz  # PyMuPDF
import docx

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TEXT_MIME_TYPES = {
    "text/plain",
    "text/markdown",
    "text/x-tex",
    "application/x-tex",
}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".tex"}


def extract_text_from_pdf(file_bytes: bytes) -> list[dict]:
    """Returns list of {text, page_number}. Raises ValueError if no text found."""
    pages = []
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if text:
                pages.append({"text": text, "page_number": i + 1})
        doc.close()
    except Exception as e:
        raise ValueError(f"INGESTION_PARSE_ERROR: Could not parse PDF: {str(e)}")

    if not pages:
        raise ValueError("INGESTION_NO_TEXT: No readable text found in PDF. It may be a scanned image.")
    return pages


def extract_text_from_docx(file_bytes: bytes) -> list[dict]:
    """Returns list of {text, page_number}. Raises ValueError if no text found."""
    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        raise ValueError(f"INGESTION_PARSE_ERROR: Could not parse DOCX: {str(e)}")

    if not full_text.strip():
        raise ValueError("INGESTION_NO_TEXT: DOCX file contains no readable text.")

    return [{"text": full_text, "page_number": None}]


def _decode_text(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text_from_plain(file_bytes: bytes) -> list[dict]:
    """Returns list of {text, page_number}. Raises ValueError if no text found."""
    text = _decode_text(file_bytes).strip()
    if not text:
        raise ValueError("INGESTION_NO_TEXT: Text file contains no readable text.")
    return [{"text": text, "page_number": None}]


def is_text_upload(content_type: str, filename: str) -> bool:
    if content_type in TEXT_MIME_TYPES:
        return True
    ext = os.path.splitext(filename or "")[1].lower()
    if content_type in {"application/octet-stream", "binary/octet-stream", ""} and ext in TEXT_EXTENSIONS:
        return True
    return False


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Chunks extracted pages into overlapping segments."""
    chunks = []
    for page in pages:
        text = page["text"]
        page_num = page["page_number"]
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"text": chunk_text, "page_number": page_num})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def ingest_document(
    file_bytes: bytes,
    filename: str,
    content_type: str,
) -> tuple[list[dict], str]:
    """
    Extracts and chunks a document.
    Returns (chunks_list, session_id).
    Each chunk: {text, page_number, file_name}
    Raises ValueError on bad input.
    """
    if len(file_bytes) == 0:
        raise ValueError("INGESTION_NO_TEXT: File is empty.")

    if content_type == "application/pdf":
        pages = extract_text_from_pdf(file_bytes)
    elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        pages = extract_text_from_docx(file_bytes)
    elif is_text_upload(content_type, filename):
        pages = extract_text_from_plain(file_bytes)
    else:
        safe_type = content_type or "unknown"
        raise ValueError(
            f"FILE_TYPE_UNSUPPORTED: Only PDF, DOCX, TXT, MD/MARKDOWN, and TEX are accepted. Got: {safe_type}"
        )

    raw_chunks = chunk_pages(pages)
    if not raw_chunks:
        raise ValueError("INGESTION_NO_TEXT: Document produced no text chunks.")

    chunks = [
        {"text": c["text"], "page_number": c["page_number"], "file_name": filename}
        for c in raw_chunks
    ]
    session_id = str(uuid.uuid4())
    return chunks, session_id
