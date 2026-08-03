import os
import time

import cache

from .instrumentation import record_parse
from .read_docx import extract_docx_content
from .read_images import extract_text_from_image
from .read_pdf import extract_pdf_content


def read_invoice(file_path:str)->str:
    """
    main function to drive and fetch the content based on the file type

    Args:
    - file_path (str): path of the file where it is located

    Returns:
    - str: content of the file

    Timing for each branch (pdf / png / docx) is recorded separately, because
    their costs differ by orders of magnitude — Tesseract OCR on a scan is the
    single most expensive non-LLM operation in the pipeline, while a docx read
    is nearly free. A single blended "parse time" would hide that.
    """
    branch = "unsupported"
    t0 = time.perf_counter()
    try:
        lower = file_path.lower()
        if lower.endswith(".pdf"):
            branch = "pdf"
            reader = extract_pdf_content
        elif lower.endswith((".png", ".jpg", ".jpeg")):
            branch = "png"
            reader = extract_text_from_image
        elif lower.endswith(".docx"):
            branch = "docx"
            reader = extract_docx_content
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

        # Cache-aside on the file's content hash, not its path: the same bytes
        # re-uploaded under a new name reuse the entry, and changed bytes under
        # the same name cannot collide with the stale one.
        raw = _bytes_of(file_path)
        if raw:
            content = cache.get_or_compute(
                cache.ocr_key(raw), lambda: reader(file_path), cache.TTL_OCR,
            )
        else:
            content = reader(file_path)
    except Exception as e:
        record_parse(branch, time.perf_counter() - t0,
                     bytes_in=_size_of(file_path), ok=False,
                     error=f"{type(e).__name__}: {e}")
        return f"Error: {str(e)}"

    # The readers swallow their own exceptions and return an "Error: ..."
    # string rather than raising, so treat that prefix as a failed parse.
    ok = not str(content).startswith(("Error:", "Error occurred:"))
    record_parse(branch, time.perf_counter() - t0,
                 bytes_in=_size_of(file_path), chars_out=len(content or ""),
                 ok=ok, error="" if ok else str(content)[:200])
    return content


def _size_of(file_path: str) -> int:
    try:
        return os.path.getsize(file_path)
    except OSError:
        return 0


def _bytes_of(file_path: str) -> bytes:
    """Read the file for content hashing. Empty on failure so the caller falls
    back to computing directly rather than caching under a bogus key."""
    try:
        with open(file_path, "rb") as fh:
            return fh.read()
    except OSError:
        return b""
