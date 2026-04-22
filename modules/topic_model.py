"""
modules/topic_model.py
======================
Topic modelling and keyword extraction using multiple strategies:

1. TF-IDF  — fast baseline (already in nlp_engine; repeated here for convenience)
2. RAKE    — Rapid Automatic Keyword Extraction (rake-nltk)
3. KeyBERT — BERT-based keyphrase extraction (if sentence-transformers installed)
4. LDA     — Latent Dirichlet Allocation via gensim or sklearn
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Optional imports ─────────────────────────────────────────────────────────
try:
    from rake_nltk import Rake
    RAKE_AVAILABLE = True
except ImportError:
    RAKE_AVAILABLE = False
    logger.warning("rake-nltk not installed. RAKE extraction unavailable.")

try:
    from keybert import KeyBERT
    KEYBERT_AVAILABLE = True
except ImportError:
    KEYBERT_AVAILABLE = False
    logger.warning("KeyBERT not installed. BERT-based extraction unavailable.")

try:
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel
    from gensim.utils import simple_preprocess
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False
    logger.warning("gensim not installed. LDA via sklearn will be used instead.")

try:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ── Main Class ───────────────────────────────────────────────────────────────

class TopicModeler:
    """
    Unified topic / keyword extraction interface.

    Usage
    -----
    tm = TopicModeler()
    result = tm.extract_all(text, sentences, n_topics=5)
    """

    def __init__(self):
        self._keybert_model: Optional[object] = None   # lazy

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def extract_all(
        self,
        text: str,
        sentences: list[str],
        n_topics: int = 5,
        top_keywords: int = 15,
    ) -> dict:
        """
        Run all available extraction methods.

        Returns
        -------
        dict with keys:
            rake_keywords, keybert_keywords, lda_topics,
            top_keywords (merged / de-duped list)
        """
        rake_kws    = self._rake_extract(text, top_n=top_keywords)
        keybert_kws = self._keybert_extract(text, top_n=top_keywords)
        lda_topics  = self._lda_topics(sentences, n_topics=n_topics)

        # Merge and de-duplicate keywords (RAKE + KeyBERT)
        merged = self._merge_keywords(rake_kws, keybert_kws, top_n=top_keywords)

        return {
            "rake_keywords":    rake_kws,
            "keybert_keywords": keybert_kws,
            "lda_topics":       lda_topics,
            "top_keywords":     merged,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # RAKE
    # ──────────────────────────────────────────────────────────────────────────

    def _rake_extract(self, text: str, top_n: int = 15) -> list[dict]:
        """
        Rapid Automatic Keyword Extraction.
        Returns list of {"keyword": str, "score": float}
        """
        if not RAKE_AVAILABLE:
            return []
        try:
            r = Rake(min_length=1, max_length=4)
            r.extract_keywords_from_text(text[:50_000])
            phrases = r.get_ranked_phrases_with_scores()
            return [
                {"keyword": phrase, "score": round(score, 2)}
                for score, phrase in phrases[:top_n]
                if len(phrase) > 2
            ]
        except Exception as e:
            logger.warning("RAKE failed: %s", e)
            return []

    # ──────────────────────────────────────────────────────────────────────────
    # KeyBERT
    # ──────────────────────────────────────────────────────────────────────────

    def _keybert_extract(self, text: str, top_n: int = 15) -> list[dict]:
        """
        BERT-based keyphrase extraction using KeyBERT.
        Returns list of {"keyword": str, "score": float}
        """
        if not KEYBERT_AVAILABLE:
            return []
        try:
            model   = self._get_keybert()
            # KeyBERT works best on ~512 token chunks
            chunk   = text[:5000]
            results = model.extract_keywords(
                chunk,
                keyphrase_ngram_range=(1, 3),
                stop_words="english",
                top_n=top_n,
                use_mmr=True,
                diversity=0.5,
            )
            return [
                {"keyword": kw, "score": round(score, 4)}
                for kw, score in results
            ]
        except Exception as e:
            logger.warning("KeyBERT failed: %s", e)
            return []

    def _get_keybert(self):
        if self._keybert_model is None:
            logger.info("Loading KeyBERT model…")
            self._keybert_model = KeyBERT()
        return self._keybert_model

    # ──────────────────────────────────────────────────────────────────────────
    # LDA Topic Modelling
    # ──────────────────────────────────────────────────────────────────────────

    def _lda_topics(self, sentences: list[str], n_topics: int = 5) -> list[dict]:
        """
        Run LDA and return topic list.
        Each topic: {"topic_id": int, "words": [str, ...], "label": str}
        """
        if len(sentences) < 5:
            return []

        if GENSIM_AVAILABLE:
            return self._lda_gensim(sentences, n_topics)
        elif SKLEARN_AVAILABLE:
            return self._lda_sklearn(sentences, n_topics)
        return []

    # --- Gensim LDA ----------------------------------------------------------

    def _lda_gensim(self, sentences: list[str], n_topics: int) -> list[dict]:
        try:
            tokenised = [simple_preprocess(s, deacc=True) for s in sentences]
            tokenised = [t for t in tokenised if t]
            if not tokenised:
                return []

            dictionary = Dictionary(tokenised)
            dictionary.filter_extremes(no_below=2, no_above=0.9)
            corpus     = [dictionary.doc2bow(doc) for doc in tokenised]

            if not corpus or not dictionary:
                return []

            lda = LdaModel(
                corpus,
                num_topics=n_topics,
                id2word=dictionary,
                passes=10,
                alpha="auto",
                eta="auto",
                random_state=42,
            )

            topics = []
            for i in range(n_topics):
                top_words = [word for word, _ in lda.show_topic(i, topn=8)]
                topics.append({
                    "topic_id": i + 1,
                    "words":    top_words,
                    "label":    f"Topic {i+1}: {', '.join(top_words[:3])}",
                })
            return topics
        except Exception as e:
            logger.warning("Gensim LDA failed: %s", e)
            return []

    # --- sklearn LDA ---------------------------------------------------------

    def _lda_sklearn(self, sentences: list[str], n_topics: int) -> list[dict]:
        try:
            vectorizer = CountVectorizer(
                max_features=500,
                stop_words="english",
                min_df=2,
            )
            dtm = vectorizer.fit_transform(sentences)
            if dtm.shape[0] < n_topics or dtm.shape[1] == 0:
                return []

            lda = LatentDirichletAllocation(
                n_components=n_topics,
                max_iter=15,
                learning_method="online",
                random_state=42,
            )
            lda.fit(dtm)

            feature_names = vectorizer.get_feature_names_out()
            topics        = []
            for i, component in enumerate(lda.components_):
                top_idx   = component.argsort()[-8:][::-1]
                top_words = [feature_names[j] for j in top_idx]
                topics.append({
                    "topic_id": i + 1,
                    "words":    top_words,
                    "label":    f"Topic {i+1}: {', '.join(top_words[:3])}",
                })
            return topics
        except Exception as e:
            logger.warning("sklearn LDA failed: %s", e)
            return []

    # ──────────────────────────────────────────────────────────────────────────
    # Merge & De-duplicate keywords
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _merge_keywords(
        rake_kws: list[dict],
        keybert_kws: list[dict],
        top_n: int = 15,
    ) -> list[dict]:
        """
        Combine RAKE and KeyBERT results, normalising scores to [0,1],
        averaging when both sources agree on a keyword.
        """
        combined: dict[str, list[float]] = {}

        def _norm(lst: list[dict]) -> list[dict]:
            if not lst:
                return []
            mx = max(item["score"] for item in lst) or 1.0
            return [{"keyword": i["keyword"], "score": i["score"] / mx} for i in lst]

        for item in _norm(rake_kws) + _norm(keybert_kws):
            kw = item["keyword"].lower().strip()
            if kw and len(kw) > 2:
                combined.setdefault(kw, []).append(item["score"])

        merged = [
            {"keyword": kw, "score": round(sum(scores) / len(scores), 4)}
            for kw, scores in combined.items()
        ]
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_n]
