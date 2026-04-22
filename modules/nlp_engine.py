"""
modules/nlp_engine.py
=====================
Core NLP processing pipeline using spaCy, NLTK, and scikit-learn.

Features
--------
- Text cleaning and normalisation
- Tokenisation & stop-word removal
- Lemmatisation
- Sentence segmentation
- Named Entity Recognition (NER)
- Keyword extraction via TF-IDF
- Part-of-speech tagging
- Research domain classification
- Highlighted / important sentences
"""

import re
import logging
import math
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)

# ── Optional heavy dependencies (graceful degradation) ───────────────────────
try:
    import spacy
    _nlp = None          # loaded lazily to save startup time
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not installed. NER and lemmatisation unavailable.")

try:
    import nltk
    _NLTK_READY = False
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    logger.warning("NLTK not installed.")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Research domain keywords for rule-based domain classification
DOMAIN_KEYWORDS = {
    "Machine Learning / AI": [
        "neural network", "deep learning", "machine learning", "artificial intelligence",
        "gradient descent", "backpropagation", "transformer", "attention mechanism",
        "reinforcement learning", "classification", "regression", "clustering",
    ],
    "Computer Vision": [
        "image segmentation", "object detection", "convolutional", "cnn", "yolo",
        "image recognition", "feature extraction", "bounding box", "pixel",
    ],
    "Natural Language Processing": [
        "natural language", "text classification", "sentiment analysis", "named entity",
        "word embedding", "bert", "gpt", "language model", "corpus", "tokenization",
    ],
    "Bioinformatics / Medical": [
        "genome", "protein", "dna", "rna", "clinical trial", "patient", "disease",
        "diagnosis", "biomarker", "medical imaging", "cancer", "drug",
    ],
    "Cybersecurity": [
        "intrusion detection", "malware", "vulnerability", "encryption", "firewall",
        "attack", "cyber", "network security", "phishing", "authentication",
    ],
    "Data Science / Analytics": [
        "data mining", "big data", "analytics", "visualization", "database",
        "sql", "predictive model", "statistical", "data warehouse",
    ],
    "Robotics / IoT": [
        "robot", "autonomous", "sensor", "actuator", "iot", "embedded system",
        "raspberry pi", "arduino", "slam", "localization",
    ],
    "Cloud / Distributed Systems": [
        "cloud computing", "microservice", "kubernetes", "docker", "distributed",
        "scalability", "serverless", "edge computing", "load balancing",
    ],
}


# ── Loader helpers ───────────────────────────────────────────────────────────

def _get_spacy_nlp():
    """Lazy-load spaCy model (en_core_web_sm preferred; fallback to blank)."""
    global _nlp
    if _nlp is not None:
        return _nlp
    if not SPACY_AVAILABLE:
        return None
    try:
        _nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy model 'en_core_web_sm' loaded.")
    except OSError:
        try:
            _nlp = spacy.load("en_core_web_md")
            logger.info("spaCy model 'en_core_web_md' loaded.")
        except OSError:
            logger.warning("No spaCy model found; using blank English model.")
            _nlp = spacy.blank("en")
    return _nlp


def _ensure_nltk():
    """Download required NLTK data (only once per session).

    NLTK 3.8+ renamed punkt -> punkt_tab and added a new tagger package.
    We try both old and new names so the code works with any NLTK version.
    """
    global _NLTK_READY
    if not NLTK_AVAILABLE or _NLTK_READY:
        return

    # Each entry: (data-path-to-check, package-id-to-download)
    resources = [
        # Sentence tokeniser — NLTK ≥3.8 uses punkt_tab
        ("tokenizers/punkt_tab/english/", "punkt_tab"),
        # Fallback for older NLTK
        ("tokenizers/punkt",              "punkt"),
        # Stop-words
        ("corpora/stopwords",             "stopwords"),
        # WordNet
        ("corpora/wordnet",               "wordnet"),
        # POS tagger — NLTK ≥3.8 ships averaged_perceptron_tagger_eng
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        # Fallback for older NLTK
        ("taggers/averaged_perceptron_tagger",     "averaged_perceptron_tagger"),
    ]
    for check_path, pkg_id in resources:
        try:
            nltk.data.find(check_path)
        except LookupError:
            try:
                nltk.download(pkg_id, quiet=True)
            except Exception as e:
                logger.debug("NLTK download skipped (%s): %s", pkg_id, e)
    _NLTK_READY = True


# ── Main Class ───────────────────────────────────────────────────────────────

class NLPEngine:
    """
    Central NLP processing hub.

    Usage
    -----
    engine = NLPEngine()
    result = engine.process(text)
    """

    def __init__(self):
        self._stopwords: Optional[set] = None

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def process(self, text: str) -> dict:
        """
        Full NLP pipeline on raw text.

        Returns
        -------
        dict with keys: cleaned_text, tokens, sentences, entities, keywords,
                         word_freq, pos_tags, domain, important_sentences,
                         paper_title, paper_authors
        """
        if not text or not text.strip():
            return self._empty_result()

        cleaned      = self.clean_text(text)
        tokens       = self.tokenize(cleaned)
        sentences    = self.segment_sentences(cleaned)
        entities     = self.extract_entities(cleaned)
        keywords     = self.extract_keywords_tfidf(cleaned, top_n=30)
        word_freq    = self._word_frequency(tokens)
        pos_tags     = self._pos_tag_sample(tokens[:200])
        domain       = self.classify_domain(cleaned)
        imp_sents    = self.highlight_sentences(sentences, keywords)
        title        = self._guess_title(text)
        authors      = self._guess_authors(text, entities)

        return {
            "cleaned_text":        cleaned,
            "tokens":              tokens,
            "sentences":           sentences,
            "entities":            entities,
            "keywords":            keywords,
            "word_freq":           word_freq,
            "pos_tags":            pos_tags,
            "domain":              domain,
            "important_sentences": imp_sents,
            "paper_title":         title,
            "paper_authors":       authors,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Text cleaning
    # ──────────────────────────────────────────────────────────────────────────

    def clean_text(self, text: str) -> str:
        """
        Clean raw PDF text:
        - Remove headers/footers heuristics
        - Remove URLs, emails
        - Normalise punctuation
        """
        # Remove URLs and emails
        text = re.sub(r"https?://\S+", " ", text)
        text = re.sub(r"\S+@\S+\.\S+", " ", text)
        
        # Remove excessively short lines (headers/footers)
        lines = [ln for ln in text.split("\n") if len(ln.strip()) > 3]
        text  = "\n".join(lines)
        
        # Normalise non-printable / bizarre chars
        text = re.sub(r"[^\x20-\x7E\x0A\x0D]", " ", text)
        
        # Fix punctuation spacing (e.g. "word , next" -> "word, next")
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        
        return text.strip()

    def beautify_text(self, text: str) -> str:
        """
        Elite 'Paragraph Beautifier':
        - Joins words split by hyphens (e.g. 'auto- \nmatic' -> 'automatic')
        - Joins lines that don't end in sentence-ending punctuation
        - Normalises whitespace
        """
        # 1. Join split words across lines
        text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
        
        # 2. Join lines that don't end in . ! ? or :
        lines = text.split("\n")
        joined_lines = []
        current_block = ""
        
        for line in lines:
            line = line.strip()
            if not line: continue
            
            if current_block:
                current_block += " " + line
            else:
                current_block = line
            
            # If line ends with sentence terminator, flush the block
            if re.search(r"[.!?:](\s*[\"']\s*)?$", line):
                joined_lines.append(current_block)
                current_block = ""
        
        if current_block:
            joined_lines.append(current_block)
            
        text = "\n\n".join(joined_lines)
        
        # Final cleanup
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    # ──────────────────────────────────────────────────────────────────────────
    # Tokenisation & stop-word removal
    # ──────────────────────────────────────────────────────────────────────────

    def tokenize(self, text: str, remove_stopwords: bool = True) -> list[str]:
        """
        Tokenise text and optionally remove stop-words.
        Returns list of lowercase alphabetic tokens (lemmatised via spaCy if available).
        """
        nlp = _get_spacy_nlp()
        if nlp is not None:
            doc    = nlp(text[:500_000])   # spaCy limit guard
            tokens = [
                token.lemma_.lower()
                for token in doc
                if token.is_alpha and len(token) > 2
                and (not remove_stopwords or not token.is_stop)
            ]
        else:
            _ensure_nltk()
            raw = re.findall(r"[a-zA-Z]{3,}", text)
            if remove_stopwords and NLTK_AVAILABLE:
                from nltk.corpus import stopwords
                stops  = set(stopwords.words("english"))
                tokens = [w.lower() for w in raw if w.lower() not in stops]
            else:
                tokens = [w.lower() for w in raw]
        return tokens

    # ──────────────────────────────────────────────────────────────────────────
    # Sentence segmentation
    # ──────────────────────────────────────────────────────────────────────────

    def segment_sentences(self, text: str) -> list[str]:
        """Return list of sentences (up to 1000 for performance)."""
        nlp = _get_spacy_nlp()
        # Fix: wrap the whole spaCy condition in parens to avoid precedence bug
        if nlp is not None and (nlp.has_pipe("senter") or nlp.has_pipe("sentencizer") or nlp.has_pipe("parser")):
            try:
                doc   = nlp(text[:200_000])
                sents = [s.text.strip() for s in doc.sents if len(s.text.strip()) > 10]
                if sents:
                    return sents[:1000]
            except Exception as e:
                logger.warning("spaCy sentence segmentation failed: %s", e)
        # NLTK fallback
        if NLTK_AVAILABLE:
            _ensure_nltk()
            try:
                from nltk.tokenize import sent_tokenize
                sents = [s.strip() for s in sent_tokenize(text) if len(s.strip()) > 10]
                return sents[:1000]
            except Exception as e:
                logger.warning("NLTK sent_tokenize failed: %s", e)
        # Pure-regex last resort (always works, no downloads needed)
        sents = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sents if len(s.strip()) > 10][:1000]

    # ──────────────────────────────────────────────────────────────────────────
    # Named Entity Recognition
    # ──────────────────────────────────────────────────────────────────────────

    def extract_entities(self, text: str) -> dict:
        """
        Run NER and return a dict grouping entities by label.
        Labels: PERSON, ORG, GPE, DATE, etc.
        """
        entities: dict[str, list[str]] = {}
        nlp = _get_spacy_nlp()
        if nlp is None or not nlp.has_pipe("ner"):
            return entities

        doc = nlp(text[:200_000])
        for ent in doc.ents:
            label = ent.label_
            value = ent.text.strip()
            if len(value) > 1:
                entities.setdefault(label, [])
                if value not in entities[label]:
                    entities[label].append(value)
        return entities

    # ──────────────────────────────────────────────────────────────────────────
    # Keyword extraction — TF-IDF
    # ──────────────────────────────────────────────────────────────────────────

    def extract_keywords_tfidf(self, text: str, top_n: int = 20) -> list[dict]:
        """
        Extract top-N keywords using TF-IDF on sentence-level docs.

        Returns
        -------
        List of {"keyword": str, "score": float}
        """
        if not SKLEARN_AVAILABLE:
            return self._fallback_keywords(text, top_n)

        sentences = self.segment_sentences(text)
        if len(sentences) < 2:
            return self._fallback_keywords(text, top_n)

        try:
            vectorizer = TfidfVectorizer(
                max_features=500,
                ngram_range=(1, 3),
                stop_words="english",
                min_df=1,
                max_df=0.85,
            )
            tfidf_matrix = vectorizer.fit_transform(sentences)
            scores       = tfidf_matrix.mean(axis=0).A1
            vocab        = vectorizer.get_feature_names_out()
            keyword_scores = sorted(
                zip(vocab, scores), key=lambda x: x[1], reverse=True
            )[:top_n]
            return [{"keyword": kw, "score": round(float(sc), 4)} for kw, sc in keyword_scores]
        except Exception as e:
            logger.warning("TF-IDF failed: %s", e)
            return self._fallback_keywords(text, top_n)

    def _fallback_keywords(self, text: str, top_n: int) -> list[dict]:
        """Simple frequency-based fallback keyword extraction."""
        tokens = self.tokenize(text)
        freq   = Counter(tokens)
        total  = max(sum(freq.values()), 1)
        return [
            {"keyword": w, "score": round(c / total, 4)}
            for w, c in freq.most_common(top_n)
        ]

    # ──────────────────────────────────────────────────────────────────────────
    # Word frequency
    # ──────────────────────────────────────────────────────────────────────────

    def _word_frequency(self, tokens: list[str]) -> dict:
        """Return {word: count} for the top-100 tokens."""
        return dict(Counter(tokens).most_common(100))

    # ──────────────────────────────────────────────────────────────────────────
    # POS tagging
    # ──────────────────────────────────────────────────────────────────────────

    def _pos_tag_sample(self, tokens: list[str]) -> list[tuple]:
        """Return POS tags for a sample of tokens."""
        if NLTK_AVAILABLE:
            _ensure_nltk()
            try:
                from nltk import pos_tag
                return pos_tag(tokens)
            except Exception:
                pass
        return [(t, "?") for t in tokens]

    # ──────────────────────────────────────────────────────────────────────────
    # Domain classification
    # ──────────────────────────────────────────────────────────────────────────

    def classify_domain(self, text: str) -> str:
        """Rule-based research domain classification."""
        lower = text.lower()
        scores: dict[str, int] = {}
        for domain, kws in DOMAIN_KEYWORDS.items():
            scores[domain] = sum(1 for kw in kws if kw in lower)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "General / Multidisciplinary"

    # ──────────────────────────────────────────────────────────────────────────
    # Sentence highlighting
    # ──────────────────────────────────────────────────────────────────────────

    def highlight_sentences(
        self, sentences: list[str], keywords: list[dict], top_n: int = 10
    ) -> list[str]:
        """
        Select the most 'important' sentences by scoring them against keywords.
        """
        if not sentences or not keywords:
            return sentences[:top_n]

        kw_set  = {kw_dict["keyword"].lower() for kw_dict in keywords}
        scored  = []
        for sent in sentences:
            words    = set(sent.lower().split())
            overlap  = len(words & kw_set)
            # Reward longer sentences (more content), penalise very long ones
            length_bonus = min(len(sent) / 200, 1.0)
            score    = overlap + length_bonus
            scored.append((score, sent))

        scored.sort(reverse=True)
        return [s for _, s in scored[:top_n]]

    # ──────────────────────────────────────────────────────────────────────────
    # Title / Author guessing from raw text
    # ──────────────────────────────────────────────────────────────────────────

    def _guess_title(self, text: str) -> str:
        """
        Heuristic: The title is usually in the first ~15 non-empty lines,
        picks the longest line that's not an obvious section heading.
        """
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        candidates = []
        for ln in lines[:15]:
            if 10 < len(ln) < 200:
                # Skip obvious headings / page artefacts
                if not re.match(r"(?i)^(abstract|introduction|references|page\s*\d)", ln):
                    candidates.append(ln)
        if not candidates:
            return ""
        # Prefer the longest candidate in the first block
        return max(candidates[:8], key=len, default="")

    def _guess_authors(self, text: str, entities: dict) -> list[str]:
        """
        Return PERSON entities found in the first portion of the document
        as likely authors.
        """
        persons = entities.get("PERSON", [])
        # Only return persons found in first 2000 chars (likely title page)
        first_chunk = text[:2000]
        return [p for p in persons if p in first_chunk][:10]

    # ──────────────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────────────

    def _empty_result(self) -> dict:
        return {
            "cleaned_text": "",
            "tokens": [],
            "sentences": [],
            "entities": {},
            "keywords": [],
            "word_freq": {},
            "pos_tags": [],
            "domain": "Unknown",
            "important_sentences": [],
            "paper_title": "",
            "paper_authors": [],
        }

    def section_word_counts(self, sections: dict) -> dict:
        """Return {section_name: word_count} for each section."""
        return {
            name: len(text.split())
            for name, text in sections.items()
            if text
        }
