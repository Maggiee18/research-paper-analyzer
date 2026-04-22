import re
import logging
import requests
import validators
import cloudscraper
import time
from typing import Dict, Tuple, Optional
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

logger = logging.getLogger(__name__)

def validate_url(url: str) -> Tuple[bool, str]:
    if not validators.url(url):
        return False, "Invalid URL format."
    return True, "Valid"

def fetch_paper_from_url(url: str) -> Dict:
    """
    Elite URL Fetcher (v3.2).
    Supported: DOI, ArXiv, ACM, IEEE, Springer, etc.
    """
    
    # 1. DOI Pattern Detection
    doi_match = re.search(r"10\.\d{4,9}/[^\s\"<>]+", url)
    if doi_match:
        doi = doi_match.group(0).split("?")[0].rstrip("/")
        logger.info(f"Resolving DOI: {doi}")
        oa_url = _resolve_unpaywall(doi)
        if oa_url: url = oa_url

    # 2. ArXiv Normalizer
    if "arxiv.org/abs/" in url:
        url = url.replace("/abs/", "/pdf/") + ".pdf"

    # 3. Tier 1: CloudScraper
    res_bytes, err = _fetch_with_scraper(url)
    if res_bytes:
        return {"bytes": res_bytes, "source": "web", "resolved_url": url, "filename": _guess_filename(url)}

    # 4. Global Discovery Fallback (Tier 2)
    # If Tier 1 failed or if it's a known high-security domain, use Selenium
    academic_hosts = ["acm.org", "ieee.org", "springer.com", "sciencedirect.com", "wiley.com", "researchgate.net", ".edu"]
    is_academic = any(host in url.lower() for host in academic_hosts)
    
    if not res_bytes or is_academic:
        logger.info(f"Pivoting to Selenium Discovery (Reason: {'Academic Host' if is_academic else '403 Forbidden Fallback'})")
        discovery_url = _fetch_with_selenium(url)
        if discovery_url:
            res_bytes, _ = _fetch_with_scraper(discovery_url)
            if res_bytes:
                return {"bytes": res_bytes, "source": "discovery", "resolved_url": discovery_url, "filename": _guess_filename(discovery_url)}

    if not res_bytes:
        raise Exception(f"Failed to fetch resource: {err or 'Access Denied (403)'}. We attempted an Elite Selenium fallback but could not find a direct PDF stream.")
    
    return {"bytes": res_bytes, "source": "web", "resolved_url": url, "filename": _guess_filename(url)}

# --- Helpers ---

def _resolve_unpaywall(doi: str) -> Optional[str]:
    try:
        r = requests.get(f"https://api.unpaywall.org/v2/{doi}?email=research@academic-suite.io", timeout=10)
        if r.status_code == 200:
            return r.json().get("best_oa_location", {}).get("url_for_pdf")
    except: return None

def _fetch_with_scraper(url: str) -> Tuple[Optional[bytes], str]:
    try:
        scraper = cloudscraper.create_scraper()
        resp = scraper.get(url, timeout=30, allow_redirects=True)
        if resp.status_code == 200 and resp.content.startswith(b"%PDF"):
            return resp.content, ""
        return None, f"HTTP {resp.status_code}"
    except Exception as e:
        return None, str(e)

def _fetch_with_selenium(url: str) -> Optional[str]:
    driver = None
    try:
        opts = Options()
        opts.add_argument("--headless")
        opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=opts)
        driver.get(url)
        time.sleep(7) # Wait for anti-bot
        
        # Search iframes
        iframes = driver.find_elements("tag name", "iframe")
        for f in iframes:
            src = f.get_attribute("src")
            title = f.get_attribute("title") or ""
            if src and (".pdf" in src.lower() or "pdf" in title.lower()):
                return src
        
        # Search links
        links = driver.find_elements("tag name", "a")
        for l in links:
            href = l.get_attribute("href")
            if href and (".pdf" in href.lower() or "/pdf/" in href.lower()):
                return href
    except: pass
    finally:
        if driver: driver.quit()
    return None

def _guess_filename(url: str) -> str:
    path = urlparse(url).path
    if path.endswith(".pdf"): return path.split("/")[-1]
    return "paper_discovery.pdf"
