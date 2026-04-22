import io
import re
import logging
import fitz  # PyMuPDF
import pdfplumber
import PyPDF2
from typing import Dict, List

logger = logging.getLogger(__name__)

def validate_pdf_bytes(pdf_bytes: bytes) -> bool:
    return pdf_bytes.startswith(b"%PDF")

def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))

def extract_text_from_pdf(pdf_bytes: bytes) -> Dict:
    """
    Multi-strategy PDF extraction.
    Priority: PyMuPDF (fitz) -> pdfplumber -> PyPDF2.
    """
    results = {
        "text": "",
        "page_count": 0,
        "metadata": {},
        "method": ""
    }
    
    # 1. Try PyMuPDF (Superior for Layout)
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            results["page_count"] = len(doc)
            results["metadata"] = doc.metadata
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n\n"
            
            if len(full_text.strip()) > 500:
                results["text"] = full_text
                results["method"] = "PyMuPDF"
                return results
    except Exception as e:
        logger.warning(f"PyMuPDF failed: {e}")

    # 2. Try pdfplumber (Fallback for tables/complex text)
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
            full_text = "\n\n".join(pages)
            if len(full_text.strip()) > 200:
                results["text"] = full_text
                results["method"] = "pdfplumber"
                results["page_count"] = len(pdf.pages)
                return results
    except Exception as e:
        logger.warning(f"pdfplumber failed: {e}")

    # 3. Last Resort: PyPDF2
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        results["text"] = "\n\n".join(pages)
        results["method"] = "PyPDF2"
        results["page_count"] = len(reader.pages)
    except Exception as e:
        logger.error(f"All PDF parsing strategies failed: {e}")
        
    return results
