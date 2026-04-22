"""
modules/similarity.py
=====================
Semantic similarity comparison between multiple research papers.

Approaches (in priority order, best available)
-----------------------------------------------
1. Sentence-Transformers (BERT embeddings)  — most accurate
2. TF-IDF cosine similarity                 — fast, offline
3. Jaccard similarity                       — minimal fallback
"""

import re
import logging
import math
from itertools import combinations
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional imports ─────────────────────────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logger.warning("sentence-transformers not installed. Using TF-IDF similarity.")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ── Main Class ───────────────────────────────────────────────────────────────

class SimilarityEngine:
    """
    Compares multiple research papers semantically.

    Usage
    -----
    engine = SimilarityEngine()
    matrix = engine.similarity_matrix(papers)
    ranked = engine.rank_similar(papers, target_index=0)
    """

    SBERT_MODEL = "all-MiniLM-L6-v2"     # lightweight & fast

    def __init__(self):
        self._sbert: Optional[object] = None

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def similarity_matrix(self, papers: list[dict]) -> dict:
        """
        Compute pairwise similarity for a list of papers.

        Parameters
        ----------
        papers : list of dicts, each having at least {"title": str, "text": str}

        Returns
        -------
        dict with keys:
            matrix   : 2-D list (N x N) of float similarity scores [0..1]
            labels   : list of paper titles / short names
            pairs    : list of {"paper_a", "paper_b", "similarity"} dicts
            method   : name of method used
        """
        if not papers:
            return {"matrix": [], "labels": [], "pairs": [], "method": "none"}

        texts  = [self._representative_text(p) for p in papers]
        labels = [self._label(p, i) for i, p in enumerate(papers)]
        n      = len(texts)

        if SBERT_AVAILABLE:
            matrix, method = self._sbert_matrix(texts)
        elif SKLEARN_AVAILABLE:
            matrix, method = self._tfidf_matrix(texts)
        else:
            matrix, method = self._jaccard_matrix(texts)

        pairs = []
        for i, j in combinations(range(n), 2):
            pairs.append({
                "paper_a":    labels[i],
                "paper_b":    labels[j],
                "similarity": round(float(matrix[i][j]) * 100, 1),  # as %
            })
        pairs.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "matrix": matrix.tolist() if hasattr(matrix, "tolist") else matrix,
            "labels": labels,
            "pairs":  pairs,
            "method": method,
        }

    def rank_similar(self, papers: list[dict], target_index: int = 0) -> list[dict]:
        """
        Rank all other papers by similarity to papers[target_index].

        Returns
        -------
        Sorted list of {"title": str, "similarity_pct": float}
        """
        result = self.similarity_matrix(papers)
        if not result["matrix"]:
            return []

        matrix = result["matrix"]
        labels = result["labels"]
        n      = len(labels)
        ranked = []
        for j in range(n):
            if j == target_index:
                continue
            ranked.append({
                "title":          labels[j],
                "similarity_pct": round(float(matrix[target_index][j]) * 100, 1),
            })
        ranked.sort(key=lambda x: x["similarity_pct"], reverse=True)
        return ranked

    # ──────────────────────────────────────────────────────────────────────────
    # Similarity backends
    # ──────────────────────────────────────────────────────────────────────────

    def _sbert_matrix(self, texts: list[str]):
        """Use Sentence-BERT to compute a similarity matrix."""
        try:
            model      = self._get_sbert()
            embeddings = model.encode(texts, convert_to_numpy=True)
            # Cosine similarity
            norms      = np.linalg.norm(embeddings, axis=1, keepdims=True)
            normed     = embeddings / np.maximum(norms, 1e-8)
            matrix     = np.dot(normed, normed.T)
            matrix     = np.clip(matrix, 0, 1)
            return matrix, "Sentence-BERT (all-MiniLM-L6-v2)"
        except Exception as e:
            logger.warning("SBERT similarity failed: %s — falling back.", e)
            if SKLEARN_AVAILABLE:
                return self._tfidf_matrix(texts)
            return self._jaccard_matrix(texts)

    def _tfidf_matrix(self, texts: list[str]):
        """TF-IDF cosine similarity matrix."""
        try:
            vectorizer = TfidfVectorizer(
                stop_words="english", max_features=3000, ngram_range=(1, 2)
            )
            tfidf   = vectorizer.fit_transform(texts)
            matrix  = cosine_similarity(tfidf)
            return matrix, "TF-IDF Cosine Similarity"
        except Exception as e:
            logger.warning("TF-IDF similarity failed: %s", e)
            return self._jaccard_matrix(texts)

    def _jaccard_matrix(self, texts: list[str]):
        """Minimal Jaccard similarity fallback."""
        n      = len(texts)
        sets   = [set(re.findall(r"\b[a-z]{4,}\b", t.lower())) for t in texts]
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i][j] = 1.0
                else:
                    inter = len(sets[i] & sets[j])
                    union = len(sets[i] | sets[j])
                    matrix[i][j] = inter / max(union, 1)
        return matrix, "Jaccard Similarity"

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_sbert(self):
        if self._sbert is None:
            logger.info("Loading Sentence-BERT model: %s", self.SBERT_MODEL)
            self._sbert = SentenceTransformer(self.SBERT_MODEL)
        return self._sbert

    @staticmethod
    def _representative_text(paper: dict) -> str:
        """Combine title + abstract + first ~1500 chars of full text."""
        parts = [
            paper.get("title", ""),
            paper.get("abstract", ""),
            paper.get("text", "")[:1500],
        ]
        return " ".join(p for p in parts if p).strip() or "unknown"

    @staticmethod
    def _label(paper: dict, index: int) -> str:
        title = paper.get("title", "").strip()
        if title:
            return title[:50] + ("…" if len(title) > 50 else "")
        return f"Paper {index + 1}"

    # ──────────────────────────────────────────────────────────────────────────
    # Plagiarism-style similarity (same as similarity but phrased differently)
    # ──────────────────────────────────────────────────────────────────────────

    def plagiarism_check(self, text_a: str, text_b: str) -> dict:
        """
        Compute similarity between two texts for plagiarism-style checking.

        Returns
        -------
        dict: {"similarity_pct": float, "verdict": str, "method": str}
        """
        papers = [
            {"title": "Paper A", "text": text_a},
            {"title": "Paper B", "text": text_b},
        ]
        result = self.similarity_matrix(papers)
        sim    = round(result["matrix"][0][1] * 100, 1)
        verdict = (
            "High Similarity ⚠️"  if sim > 70 else
            "Moderate Similarity" if sim > 40 else
            "Low Similarity ✅"
        )
        return {
            "similarity_pct": sim,
            "verdict":        verdict,
            "method":         result["method"],
        }
