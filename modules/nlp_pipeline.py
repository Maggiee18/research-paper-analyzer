import spacy
import yake
import logging
from typing import Dict, List
from config import SPACY_MODEL, TOP_KEYWORDS

logger = logging.getLogger(__name__)

# Load SpaCy model once
try:
    nlp = spacy.load(SPACY_MODEL)
except Exception:
    import os
    os.system(f"python -m spacy download {SPACY_MODEL}")
    nlp = spacy.load(SPACY_MODEL)

def analyse(text: str, pdf_meta: Dict = None) -> Dict:
    """Core NLP pipeline: title, keywords, entities, domain classification."""
    doc = nlp(text[:50000]) # Process large chunks but cap for memory
    
    # 1. Keywords (Yake - Ultra Fast)
    kw_extractor = yake.KeywordExtractor(lan="en", n=2, dedupLim=0.9, top=TOP_KEYWORDS)
    kws = kw_extractor.extract_keywords(text)
    formatted_kws = [{"keyword": k[0], "score": k[1]} for k in kws]
    
    # 2. Entities
    entities = [{"text": e.text, "label": e.label_} for e in doc.ents if len(e.text) > 2][:30]
    
    # 3. Domain Detection (Rule-based for reliability)
    domain = _detect_domain(text)
    
    # 4. Title Extraction (Fallback to Meta)
    title = (pdf_meta or {}).get("title") or _extract_title(text) or "Untitled Research Paper"

    return {
        "title": title,
        "domain": domain,
        "keywords": formatted_kws,
        "entities": entities,
        "word_count": len(text.split()),
        "abstract": _extract_abstract(text)
    }

def _detect_domain(text: str) -> str:
    categories = {
        "Computer Science": ["algorithm", "neural", "computation", "network", "software"],
        "Medicine & Biology": ["patient", "clinical", "protein", "disease", "treatment"],
        "Physics": ["quantum", "wave", "particles", "atoms", "gravity"],
        "Finance": ["market", "investment", "portfolio", "trading", "equity"]
    }
    scores = {cat: 0 for cat in categories}
    low_text = text.lower()
    for cat, kws in categories.items():
        for kw in kws:
            if kw in low_text: scores[cat] += 1
    
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General Research"

def _extract_title(text: str) -> str:
    # Heuristic: First non-empty lines before "Abstract"
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    for i, line in enumerate(lines[:10]):
        if "abstract" in line.lower() and i > 0:
            return lines[i-1]
    return lines[0] if lines else ""

def _extract_abstract(text: str) -> str:
    match = re.search(r"(?i)abstract[\s:]+(.*?)(?:\n\s*1\s+introduction|\n\s*introduction)", text, re.DOTALL)
    if match: return match.group(1).strip()
    return ""

import re # needed for the regex above
