import os
import time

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
            content = extract_pdf_content(file_path)
        elif lower.endswith((".png", ".jpg", ".jpeg")):
            branch = "png"
            content = extract_text_from_image(file_path)
        elif lower.endswith(".docx"):
            branch = "docx"
            content = extract_docx_content(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")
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
