"""
modules/pdf_reader.py
=====================
Handles all PDF reading and text extraction operations.
Supports:
  - Normal PDFs via PyPDF2
  - Fallback to pdfplumber for complex layouts
  - OCR via pytesseract for scanned PDFs
  - Metadata extraction (title, author, DOI, page count)
"""

import re
import io
import os
import logging
import requests
import validators
import gdown
import cloudscraper
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from pathlib import Path
from typing import Optional, Tuple
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

logger = logging.getLogger(__name__)

# ── Optional imports (graceful degradation) ─────────────────────────────────
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    logger.warning("PyPDF2 not installed. Primary extraction unavailable.")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber not installed. Fallback extraction unavailable.")

try:
    import pytesseract
    from PIL import Image
    from pdf2image import convert_from_path, convert_from_bytes
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("pytesseract / pdf2image not installed. OCR unavailable.")


# ── Main Class ───────────────────────────────────────────────────────────────

class PDFReader:
    """
    Extracts text and metadata from research paper PDF files.

    Usage
    -----
    reader = PDFReader()
    result = reader.read_pdf(file_path_or_bytes)
    text = result["full_text"]
    meta = result["metadata"]
    """

    # Common section headings found in research papers
    SECTION_PATTERNS = {
        "abstract":     r"(?i)\babstract\b",
        "introduction": r"(?i)\b(?:1[\.\s]?\s*)?introduction\b",
        "methodology":  r"(?i)\b(?:\d[\.\s]?\s*)?(?:method(?:ology|s)?|materials?\s+and\s+methods?|approach|proposed\s+method)\b",
        "results":      r"(?i)\b(?:\d[\.\s]?\s*)?(?:results?(?:\s+and\s+discussions?)?|findings?|experiments?)\b",
        "conclusion":   r"(?i)\b(?:\d[\.\s]?\s*)?(?:conclusions?|summary|closing\s+remarks?)\b",
        "references":   r"(?i)\b(?:references?|bibliography|works?\s+cited)\b",
    }

    def __init__(self, ocr_language: str = "eng"):
        self.ocr_language = ocr_language

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def read_pdf(self, source) -> dict:
        """
        Main entry point.

        Parameters
        ----------
        source : str | Path | bytes | BytesIO
            PDF file path or raw bytes.

        Returns
        -------
        dict with keys:
            full_text, pages, metadata, sections, is_scanned
        """
        pdf_bytes = self._load_bytes(source)
        metadata  = self._extract_metadata(pdf_bytes)

        # Try PyPDF2 first
        text_pages, success = self._extract_pypdf2(pdf_bytes)

        # Fallback to pdfplumber if text is too short
        if not success or sum(len(p) for p in text_pages) < 200:
            text_pages, success = self._extract_pdfplumber(pdf_bytes)

        # Last resort: OCR
        is_scanned = False
        if not success or sum(len(p) for p in text_pages) < 100:
            is_scanned = True
            text_pages = self._extract_ocr(pdf_bytes)

        full_text = "\n\n".join(text_pages)
        sections  = self._detect_sections(full_text)

        logger.info(
            "PDF read: %d pages | %d chars | scanned=%s",
            len(text_pages), len(full_text), is_scanned
        )

        return {
            "full_text": full_text,
            "pages":     text_pages,
            "metadata":  metadata,
            "sections":  sections,
            "is_scanned": is_scanned,
            "page_count": len(text_pages),
        }

    def validate_pdf(self, source) -> tuple[bool, str]:
        """Quick validation — returns (is_valid, error_message)."""
        try:
            pdf_bytes = self._load_bytes(source)
            if not pdf_bytes.startswith(b"%PDF"):
                return False, "File does not appear to be a valid PDF."
            if len(pdf_bytes) < 1024:
                return False, "PDF file is too small to contain meaningful content."
            return True, "Valid PDF"
        except Exception as e:
            return False, str(e)

    def download_pdf_from_url(self, url: str) -> Tuple[Optional[bytes], str]:
        """
        Elite URL Download System (v2).
        Handles DOI, cloud links, arXiv, and dynamic publisher pages.
        """
        if not validators.url(url):
            return None, "Invalid URL format."

        # 1. Security & Scheme Check
        parsed = urlparse(url)
        if parsed.scheme not in ["http", "https"]:
            return None, f"Unsupported URL scheme: {parsed.scheme}"

        # 2. DOI Detection & Resolution
        # Look for DOI pattern anywhere in the URL (common in ACM/IEEE links)
        doi_match = re.search(r"10\.\d{4,9}/[^\s\"<>]+", url)
        if doi_match:
            doi = doi_match.group(0)
            # Remove trailing slashes or common url noise from DOI
            doi = doi.split("?")[0].split("#")[0].rstrip("/")
            logger.info(f"Detected DOI: {doi}. Resolving via Elite Knowledge Graph...")
            resolved_url = self._resolve_doi(doi)
            if resolved_url:
                logger.info(f"Resolved DOI to direct resource: {resolved_url}")
                url = resolved_url

        # 3. Cloud/arXiv Special Case
        url = self._resolve_cloud_urls(url)
        if "drive.google.com" in url:
            return self._download_from_drive(url)

        # 4. Tier 1: CloudScraper (Bypass simple anti-bot)
        res_bytes, err = self._fetch_with_scraper(url)
        if res_bytes:
            return res_bytes, ""

        # 5. Tier 2: Academic Domain Detection & Discovery
        # If we get a 403 on a major publisher, we pivot to Selenium immediately
        academic_hosts = ["acm.org", "ieee.org", "springer.com", "sciencedirect.com", "wiley.com"]
        is_academic = any(host in url.lower() for host in academic_hosts)
        
        if is_academic:
            logger.info(f"Academic host detected ({url}). Pivoting to Selenium Discovery...")
            discovery_url = self._fetch_with_selenium(url)
            if discovery_url:
                res_bytes, err = self._fetch_with_scraper(discovery_url)
                if res_bytes: return res_bytes, ""
        else:
            # Standard discovery for other hosts
            logger.info(f"Main URL failed. Attempting universal discovery: {url}")
            discovered_url = self._discover_pdf_in_html(url)
            if discovered_url and discovered_url != url:
                res_bytes, err = self._fetch_with_scraper(discovered_url)
                if res_bytes: return res_bytes, ""

            # Standard Selenium Fallback
            logger.info(f"Standard fetch failed. Initializing Elite Selenium Fallback: {url}")
            fallback_url = self._fetch_with_selenium(url)
            if fallback_url:
                return self._fetch_with_scraper(fallback_url)

        return None, err or "Could not retrieve PDF. The paper might be behind a paywall."

    # ── Elite Engine Components ──────────────────────────────────────────────

    def _resolve_doi(self, doi: str) -> Optional[str]:
        """Resolve a DOI to a direct PDF link using Unpaywall."""
        try:
            # Using a generic research email as required by Unpaywall API
            api_url = f"https://api.unpaywall.org/v2/{doi}?email=research@academic-suite.io"
            r = requests.get(api_url, timeout=10)
            if r.status_code == 200:
                data = r.json()
                best_oa = data.get("best_oa_location")
                if best_oa:
                    return best_oa.get("url_for_pdf")
            return None
        except:
            return None

    def _fetch_with_scraper(self, url: str) -> Tuple[Optional[bytes], str]:
        """Fetch URL using cloudscraper to bypass basic Cloudflare."""
        try:
            scraper = cloudscraper.create_scraper()
            response = scraper.get(url, timeout=30, stream=True, allow_redirects=True)
            
            if response.status_code == 403:
                return None, "Forbidden (403). Automated access is blocked by the publisher."
            
            # Check maximum size (60MB)
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > 60 * 1024 * 1024:
                return None, "File is too large (Maximum: 60MB)."

            # Verify PDF header
            chunk = next(response.iter_content(chunk_size=1024), b"")
            if chunk.startswith(b"%PDF"):
                return chunk + response.content, ""
            
            return None, "Target URL did not return a valid PDF."
        except Exception as e:
            return None, str(e)

    def _fetch_with_selenium(self, url: str) -> Optional[str]:
        """Use Selenium to find a PDF link in dynamic JS content."""
        driver = None
        try:
            chrome_options = Options()
            chrome_options.add_argument("--headless")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

            service = Service(ChromeDriverManager().install())
            driver = webdriver.Chrome(service=service, options=chrome_options)
            driver.get(url)
            time.sleep(7)  # Increased wait for academic anti-bot tokens

            # Search for PDF links or buttons with download intent
            # Priority 1: Check for iframes (common in ACM/IEEE viewers)
            iframes = driver.find_elements("tag name", "iframe")
            for iframe in iframes:
                src = iframe.get_attribute("src")
                title = iframe.get_attribute("title") or ""
                if src and (".pdf" in src.lower() or "pdf" in title.lower()):
                    return src

            # Search for PDF links or buttons with download intent
            links = driver.find_elements("tag name", "a")
            for link in links:
                try:
                    href = link.get_attribute("href")
                    alt  = link.get_attribute("alt") or ""
                    text = link.text.lower()
                    
                    if href and (".pdf" in href.lower() or "/pdf/" in href.lower() or "download" in text):
                        if ".pdf" in href.lower() or "/pdf/" in href.lower():
                            return href
                except:
                    continue
            return None
        except Exception as e:
            logger.error(f"Selenium fallback failed: {e}")
            return None
        finally:
            if driver:
                driver.quit()

    # ── Private URL Helpers ──────────────────────────────────────────────────

    def _resolve_cloud_urls(self, url: str) -> str:
        """Fix/Normalize common academic and cloud links."""
        # arXiv
        if "arxiv.org/abs/" in url:
            url = url.replace("/abs/", "/pdf/")
            if not url.endswith(".pdf"):
                url += ".pdf"
        
        # Dropbox
        if "dropbox.com" in url and "dl=0" in url:
            url = url.replace("dl=0", "dl=1")
        
        return url

    def _download_from_drive(self, url: str) -> Tuple[Optional[bytes], str]:
        """Download public PDF from Google Drive using gdown."""
        try:
            # gdown can extract ID from standard share links
            # Output is a temporary file or bytes if we use io.BytesIO
            import io
            buf = io.BytesIO()
            # fuzzy=True allows extracting ID from various link formats
            res = gdown.download(url, buf, quiet=True, fuzzy=True)
            if res:
                pdf_bytes = buf.getvalue()
                if pdf_bytes.startswith(b"%PDF"):
                    return pdf_bytes, ""
            return None, "Google Drive file not accessible. Ensure 'Anyone with the link can view' is enabled."
        except Exception as e:
            logger.error(f"GDown failure: {e}")
            return None, f"Google Drive error: {str(e)}"

    def _fetch_url_resource(self, url: str) -> Tuple[Optional[bytes], str]:
        """Perform standard HTTP GET and verify PDF content."""
        try:
            session = requests.Session()
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/pdf,application/octet-stream,text/html,*/*",
            }
            response = session.get(url, headers=headers, timeout=30, stream=True, allow_redirects=True)
            
            if response.status_code == 403:
                return None, "Access Denied (403). Publisher blocked bot access."
            
            response.raise_for_status()

            # Inspect headers and first few bytes
            content_type = response.headers.get("Content-Type", "").lower()
            
            # Read first chunk to verify binary
            first_chunk = b""
            it = response.iter_content(chunk_size=1024)
            try:
                first_chunk = next(it)
            except StopIteration:
                pass

            if first_chunk.startswith(b"%PDF"):
                # Consume the rest
                full_bytes = first_chunk + response.content # Note: .content reads the rest if streamed
                return full_bytes, ""
            
            return None, f"Not a PDF (Type: {content_type})"

        except Exception as e:
            return None, str(e)

    def _discover_pdf_in_html(self, url: str) -> Optional[str]:
        """Parse HTML page to find a direct .pdf link."""
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if "text/html" not in r.headers.get("Content-Type", ""):
                return None
            
            soup = BeautifulSoup(r.text, "html.parser")
            # Look for common "Download PDF" links
            for a in soup.find_all("a", href=True):
                href = a["href"]
                # Match .pdf extension OR links containing '/pdf/'
                if href.lower().endswith(".pdf") or "/pdf/" in href.lower():
                    # Resolve relative URLs
                    return urljoin(url, href)
            return None
        except:
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _load_bytes(self, source) -> bytes:
        """Normalise different input types to raw bytes."""
        if isinstance(source, (str, Path)):
            with open(source, "rb") as f:
                return f.read()
        if hasattr(source, "read"):          # file-like (BytesIO, UploadedFile)
            return source.read()
        if isinstance(source, bytes):
            return source
        raise TypeError(f"Unsupported source type: {type(source)}")

    # --- Metadata ------------------------------------------------------------

    def _extract_metadata(self, pdf_bytes: bytes) -> dict:
        """Extract PDF metadata dict (title, author, DOI, etc.)."""
        meta = {
            "title": "",
            "author": "",
            "subject": "",
            "creator": "",
            "producer": "",
            "doi": "",
            "creation_date": "",
        }

        if PYPDF2_AVAILABLE:
            try:
                reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
                info   = reader.metadata or {}
                meta["title"]         = info.get("/Title", "")   or ""
                meta["author"]        = info.get("/Author", "")  or ""
                meta["subject"]       = info.get("/Subject", "") or ""
                meta["creator"]       = info.get("/Creator", "") or ""
                meta["producer"]      = info.get("/Producer","") or ""
                meta["creation_date"] = str(info.get("/CreationDate", ""))
            except Exception as e:
                logger.debug("Metadata extraction error: %s", e)

        return meta

    # --- PyPDF2 extraction ---------------------------------------------------

    def _extract_pypdf2(self, pdf_bytes: bytes) -> tuple[list[str], bool]:
        if not PYPDF2_AVAILABLE:
            return [], False
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            pages  = [page.extract_text() or "" for page in reader.pages]
            success = any(len(p) > 50 for p in pages)
            return pages, success
        except Exception as e:
            logger.debug("PyPDF2 error: %s", e)
            return [], False

    # --- pdfplumber extraction -----------------------------------------------

    def _extract_pdfplumber(self, pdf_bytes: bytes) -> tuple[list[str], bool]:
        if not PDFPLUMBER_AVAILABLE:
            return [], False
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            success = any(len(p) > 50 for p in pages)
            return pages, success
        except Exception as e:
            logger.debug("pdfplumber error: %s", e)
            return [], False

    # --- OCR extraction ------------------------------------------------------

    def _extract_ocr(self, pdf_bytes: bytes) -> list[str]:
        if not OCR_AVAILABLE:
            logger.warning("OCR requested but dependencies missing.")
            return ["[OCR unavailable — install pytesseract and pdf2image]"]
        try:
            images = convert_from_bytes(pdf_bytes, dpi=300)
            pages  = []
            for img in images:
                text = pytesseract.image_to_string(img, lang=self.ocr_language)
                pages.append(text)
            return pages
        except Exception as e:
            logger.error("OCR failed: %s", e)
            return [f"[OCR error: {e}]"]

    # --- Section detection ---------------------------------------------------

    def _detect_sections(self, text: str) -> dict:
        """
        Split text into labelled sections using heading patterns.
        Returns a dict like {"abstract": "...", "introduction": "...", ...}
        """
        sections = {k: "" for k in self.SECTION_PATTERNS}
        lines    = text.split("\n")
        current  = "preamble"
        buf      = []

        section_map = {"preamble": []}
        for k in self.SECTION_PATTERNS:
            section_map[k] = []

        for line in lines:
            matched = False
            for sec_name, pattern in self.SECTION_PATTERNS.items():
                if re.search(pattern, line) and len(line.strip()) < 80:
                    # Save previous buffer
                    section_map[current].append("\n".join(buf))
                    buf     = []
                    current = sec_name
                    matched = True
                    break
            if not matched:
                buf.append(line)

        section_map[current].append("\n".join(buf))

        for k in self.SECTION_PATTERNS:
            sections[k] = "\n".join(section_map[k]).strip()

        # DOI extraction (bonus)
        doi_match = re.search(
            r"(?:doi|DOI)[:\s]*(10\.\d{4,9}/[^\s\"<>]+)", text
        )
        sections["doi"] = doi_match.group(1) if doi_match else ""

        return sections

    # --- Citation count detection --------------------------------------------

    def count_citations(self, text: str) -> int:
        """Rough heuristic: count bracketed numbers like [1], [2,3] as citations."""
        citations = re.findall(r"\[[\d,\s]+\]", text)
        return len(citations)

    def extract_doi(self, text: str) -> str:
        """Extract DOI string from text."""
        match = re.search(r"(?:doi|DOI)[:\s]*(10\.\d{4,9}/[^\s\"<>]+)", text)
        return match.group(1) if match else ""
