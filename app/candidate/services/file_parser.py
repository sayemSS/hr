"""
File Parser
===========
Parses PDF and DOCX files into plain text.

New in this version:
- Image-based PDF detection (Canva, scanned, picture CVs)
- Returns page images alongside text for Vision OCR fallback
- OCR fallback via Groq Vision (no pytesseract needed)
"""

import base64
import os
import tempfile
from typing import Optional, Tuple

import fitz  # PyMuPDF
from docx import Document

from app.core.config import get_settings
from app.utils.helpers import FileParsingError, get_logger

logger = get_logger(__name__)

# Minimum characters to consider a page "text-based"
IMAGE_TEXT_THRESHOLD = 100


def _write_temp_file(data: bytes, suffix: str) -> str:
    try:
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(data)
        return path
    except Exception as exc:
        logger.error("Failed to write temporary file", extra={"error": str(exc)})
        raise FileParsingError("Failed to write temporary file") from exc


def _render_page_to_base64(page: fitz.Page) -> str:
    """Render a PDF page to a base64 PNG string (for Vision OCR)."""
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x resolution for clarity
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")


def _parse_pdf(path: str) -> Tuple[str, list]:
    """
    Parse PDF using PyMuPDF.

    Returns:
        (full_text, page_images_b64)
        - full_text: extracted text (may be empty for image-based PDFs)
        - page_images_b64: list of base64 PNG strings per page (for Vision fallback)
    """
    try:
        doc = fitz.open(path)
        pages_text = []
        pages_images = []

        for page_num, page in enumerate(doc):
            # Extract text with layout-aware block sorting
            blocks = page.get_text("blocks")
            blocks.sort(key=lambda b: (b[1], b[0]))
            page_text = "\n".join(b[4].strip() for b in blocks if b[4].strip())
            pages_text.append(page_text)

            # Always render image (used as Vision fallback)
            pages_images.append(_render_page_to_base64(page))

        doc.close()

        full_text = "\n\n".join(pages_text)

        if not full_text.strip():
            logger.warning("PDF extraction returned empty text — likely image-based.")

        return full_text, pages_images

    except Exception as exc:
        logger.error("Failed to parse PDF", extra={"error": str(exc)})
        raise FileParsingError("Failed to parse PDF") from exc
    finally:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


def _parse_docx(path: str) -> str:
    try:
        document = Document(path)
        texts = [p.text for p in document.paragraphs]
        return "\n".join(texts)
    except Exception as exc:
        logger.error("Failed to parse DOCX", extra={"error": str(exc)})
        raise FileParsingError("Failed to parse DOCX") from exc
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def is_image_based_pdf(text: str) -> bool:
    """Return True if extracted text is too short — likely an image-based PDF."""
    return len(text.strip()) < IMAGE_TEXT_THRESHOLD


def extract_text_from_file(
    file_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
) -> str:
    """
    Extract text from a PDF or DOCX file.

    For image-based PDFs (Canva, scanned), returns empty string —
    caller should check is_image_based_pdf() and use extract_pages_from_file()
    to get page images for Vision OCR.
    """
    ctype = (content_type or "").lower()
    name = (filename or "").lower()

    if "pdf" in ctype or name.endswith(".pdf"):
        path = _write_temp_file(file_bytes, suffix=".pdf")
        text, _ = _parse_pdf(path)
        return text

    if "word" in ctype or "officedocument" in ctype or name.endswith(".docx"):
        path = _write_temp_file(file_bytes, suffix=".docx")
        return _parse_docx(path)

    logger.error(
        "Unsupported file type",
        extra={"content_type": content_type, "filename": filename},
    )
    raise FileParsingError("Unsupported file type. Only PDF and DOCX are allowed.")


def extract_text_and_images(
    file_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
) -> Tuple[str, list]:
    """
    Extract text AND page images from a PDF.

    Returns:
        (text, page_images_b64)
        - text: extracted text (empty string for image-based PDFs)
        - page_images_b64: list of base64 PNG strings (used by Vision OCR)

    For DOCX files, page_images_b64 will be an empty list.
    """
    ctype = (content_type or "").lower()
    name = (filename or "").lower()

    if "pdf" in ctype or name.endswith(".pdf"):
        path = _write_temp_file(file_bytes, suffix=".pdf")
        return _parse_pdf(path)

    if "word" in ctype or "officedocument" in ctype or name.endswith(".docx"):
        path = _write_temp_file(file_bytes, suffix=".docx")
        text = _parse_docx(path)
        return text, []

    raise FileParsingError("Unsupported file type. Only PDF and DOCX are allowed.")
