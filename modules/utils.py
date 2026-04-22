"""
modules/utils.py
================
Shared utility functions used across the Research Paper Analyzer.

Includes
--------
- Sentiment / tone detection
- Text statistics
- Export helpers (TXT, CSV, JSON, PDF report)
- Section-wise word count
- Citation resolver
"""

import re
import json
import csv
import io
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Optional exports ─────────────────────────────────────────────────────────
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


# ════════════════════════════════════════════════════════════════════════════
# Sentiment / Tone Detection
# ════════════════════════════════════════════════════════════════════════════

class ToneAnalyzer:
    """
    Rule-based sentiment / tone detector for research paper text.

    Tones: Positive, Neutral, Critical, Exploratory
    """

    POSITIVE_WORDS = {
        "novel", "innovative", "effective", "efficient", "significant",
        "improved", "superior", "outperforms", "promising", "robust",
        "accurate", "valuable", "successful", "remarkable", "excellent",
        "breakthrough", "advancing", "enhance", "gain", "better",
    }
    NEGATIVE_WORDS = {
        "limitation", "problem", "challenge", "failure", "error",
        "drawback", "difficult", "constraint", "insufficient", "poor",
        "flawed", "inadequate", "suboptimal", "worse", "unsatisfactory",
    }
    EXPLORATORY_WORDS = {
        "explore", "investigate", "propose", "suggest", "future",
        "potential", "hypothesis", "assumption", "experiment", "trial",
        "preliminary", "initial", "study", "research", "analyze",
    }
    CRITICAL_WORDS = {
        "critique", "criticize", "argue", "contrary", "however",
        "although", "despite", "inconsistent", "questionable", "misleading",
        "overestimate", "underestimate", "ambiguous", "controversial",
    }

    def analyze(self, text: str) -> dict:
        """
        Returns
        -------
        dict with keys: tone, scores, confidence
        """
        lower  = text.lower()
        words  = re.findall(r"\b[a-z]+\b", lower)
        total  = max(len(words), 1)

        pos_count   = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg_count   = sum(1 for w in words if w in self.NEGATIVE_WORDS)
        expl_count  = sum(1 for w in words if w in self.EXPLORATORY_WORDS)
        crit_count  = sum(1 for w in words if w in self.CRITICAL_WORDS)

        scores = {
            "Positive":    round(pos_count  / total * 100, 2),
            "Neutral":     round((total - pos_count - neg_count - expl_count - crit_count) / total * 100, 2),
            "Exploratory": round(expl_count / total * 100, 2),
            "Critical":    round(crit_count  / total * 100, 2),
        }

        # Determine dominant tone
        raw = {
            "Positive":    pos_count,
            "Exploratory": expl_count,
            "Critical":    crit_count,
        }
        tone = max(raw, key=raw.get) if max(raw.values()) > 0 else "Neutral"

        # Confidence = proportion of the winning category
        dominant_count = raw.get(tone, 0)
        confidence = round(dominant_count / max(total / 10, 1), 1)

        return {
            "tone":       tone,
            "scores":     scores,
            "confidence": min(confidence, 100.0),
            "emoji": {
                "Positive":    "😊",
                "Neutral":     "😐",
                "Exploratory": "🔍",
                "Critical":    "🧐",
            }.get(tone, "😐"),
        }


# ════════════════════════════════════════════════════════════════════════════
# Text Statistics
# ════════════════════════════════════════════════════════════════════════════

def text_statistics(text: str, sentences: list = None) -> dict:
    """Return basic word/sentence/reading-time stats."""
    words     = re.findall(r"\b\w+\b", text)
    chars     = len(text)
    word_count = len(words)
    sent_count = len(sentences) if sentences else len(re.split(r"[.!?]+", text))
    avg_word_len = round(sum(len(w) for w in words) / max(word_count, 1), 1)
    # Average adult reads 250 wpm
    reading_min = round(word_count / 250, 1)

    return {
        "word_count":    word_count,
        "char_count":    chars,
        "sentence_count": sent_count,
        "avg_word_length": avg_word_len,
        "reading_time_min": reading_min,
        "unique_words":  len(set(w.lower() for w in words)),
    }


# ════════════════════════════════════════════════════════════════════════════
# Export
# ════════════════════════════════════════════════════════════════════════════

class Exporter:
    """
    Converts analysis results to various download formats.
    All methods return bytes (ready for st.download_button).
    """

    # ── TXT ──────────────────────────────────────────────────────────────────

    @staticmethod
    def to_txt(analysis: dict) -> bytes:
        """Export a human-readable text summary."""
        lines = [
            "=" * 60,
            "  RESEARCH PAPER ANALYZER — SUMMARY REPORT",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "=" * 60,
            "",
        ]

        def section(title: str, content: str):
            lines.append(f"\n{'─' * 40}")
            lines.append(f"  {title.upper()}")
            lines.append(f"{'─' * 40}")
            lines.append(content or "N/A")

        section("Paper Title",   analysis.get("title", ""))
        section("Authors",       ", ".join(analysis.get("authors", [])))
        section("Research Domain", analysis.get("domain", ""))
        section("DOI",           analysis.get("doi", ""))
        section("Abstract",      analysis.get("abstract", ""))
        section("Short Summary", analysis.get("summary", {}).get("short", ""))
        section("Detailed Summary", analysis.get("summary", {}).get("detailed", ""))

        kws = analysis.get("keywords", [])
        section("Top Keywords", ", ".join(k["keyword"] for k in kws[:20] if isinstance(k, dict)))

        topics = analysis.get("topics", {}).get("lda_topics", [])
        if topics:
            lines.append("\n" + "─" * 40)
            lines.append("  LDA TOPICS")
            lines.append("─" * 40)
            for t in topics:
                lines.append(f"  {t.get('label','')}")

        section("Tone / Sentiment", analysis.get("tone", {}).get("tone", ""))
        section("Future Work",
                "\n".join(f"  • {s}" for s in analysis.get("future_work", [])))

        return "\n".join(lines).encode("utf-8")

    # ── CSV ──────────────────────────────────────────────────────────────────

    @staticmethod
    def to_csv(keywords: list[dict]) -> bytes:
        """Export keywords as CSV."""
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["keyword", "score"])
        writer.writeheader()
        for kw in keywords:
            writer.writerow({"keyword": kw.get("keyword", ""), "score": kw.get("score", 0)})
        return buf.getvalue().encode("utf-8")

    # ── JSON ─────────────────────────────────────────────────────────────────

    @staticmethod
    def to_json(analysis: dict) -> bytes:
        """Export full analysis as pretty-printed JSON."""
        # Remove non-serialisable types
        safe = _make_serialisable(analysis)
        return json.dumps(safe, indent=2, ensure_ascii=False).encode("utf-8")

    # ── PDF Report ───────────────────────────────────────────────────────────

    @staticmethod
    def to_pdf_report(analysis: dict) -> bytes:
        """
        Generate a formatted PDF report using fpdf2.

        All strings are passed through _safe_str() before being sent to fpdf
        so that Unicode characters (em dashes, smart quotes, emoji, etc.)
        never reach the Latin-1-only built-in Helvetica font.
        """
        if not FPDF_AVAILABLE:
            logger.warning("fpdf2 not installed; returning TXT fallback.")
            return Exporter.to_txt(analysis)

        # Convenience: sanitise every value going into the PDF
        def s(text) -> str:
            """Shorthand: convert to str and sanitise to Latin-1."""
            return _safe_str(str(text) if text is not None else "")

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # ── Title bar ────────────────────────────────────────────────────────
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(30, 80, 160)
        pdf.cell(0, 12, s("Research Paper Analyzer - Report"), ln=True, align="C")
        pdf.set_text_color(0, 0, 0)

        # ── Date ─────────────────────────────────────────────────────────────
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(
            0, 6,
            s(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
            ln=True, align="C",
        )
        pdf.ln(4)

        # ── Helper closures ──────────────────────────────────────────────────
        def heading(text: str):
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_fill_color(220, 235, 255)
            pdf.cell(0, 8, s(text), ln=True, fill=True)
            pdf.ln(1)

        def body(text: str, size: int = 10):
            pdf.set_font("Helvetica", "", size)
            cleaned = s(text) if text else "N/A"
            pdf.multi_cell(0, 6, cleaned)
            pdf.ln(2)

        # ── Content sections ─────────────────────────────────────────────────
        heading("Paper Title")
        body(analysis.get("title", "Unknown"))

        heading("Authors")
        authors = ", ".join(analysis.get("authors", []))
        body(authors or "Not detected")

        heading("Research Domain")
        body(analysis.get("domain", ""))

        heading("DOI")
        body(analysis.get("doi", "") or "Not found")

        heading("Abstract (excerpt)")
        abstract = analysis.get("abstract", "") or ""
        body(abstract[:600] + ("..." if len(abstract) > 600 else ""))

        heading("Short Summary")
        body(analysis.get("summary", {}).get("short", ""))

        heading("Top Keywords")
        kws = analysis.get("keywords", [])
        kw_text = ", ".join(k["keyword"] for k in kws[:20] if isinstance(k, dict))
        body(kw_text or "None extracted")

        heading("Research Tone")
        tone_info = analysis.get("tone", {})
        # Emoji stripped by _safe_str; state the tone as plain text
        tone_label = tone_info.get("tone", "Unknown")
        scores     = tone_info.get("scores", {})
        score_str  = "  |  ".join(f"{k}: {v}%" for k, v in scores.items())
        body(f"{tone_label}   ({score_str})")

        heading("Statistics")
        stats = analysis.get("stats", {})
        stat_lines = [
            f"Words: {stats.get('word_count', 0):,}",
            f"Sentences: {stats.get('sentence_count', 0):,}",
            f"Reading time: {stats.get('reading_time_min', 0)} min",
            f"Citations: {analysis.get('citations', 0)}",
            f"Pages: {analysis.get('page_count', 0)}",
        ]
        body("\n".join(stat_lines))

        heading("Future Work Suggestions")
        fw = analysis.get("future_work", [])
        fw_text = "\n".join(f"* {sent}" for sent in fw) if fw else "None detected"
        body(fw_text)

        return bytes(pdf.output())


# ════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ════════════════════════════════════════════════════════════════════════════

# Map of Unicode characters that commonly appear in research PDFs to their
# nearest Latin-1 / ASCII equivalents (fpdf2 built-in fonts require Latin-1).
_UNICODE_REPLACEMENTS = str.maketrans({
    "\u2014": "-",    # em dash  —
    "\u2013": "-",    # en dash  –
    "\u2012": "-",    # figure dash
    "\u2015": "-",    # horizontal bar
    "\u2018": "'",    # left single quotation mark  \u2018
    "\u2019": "'",    # right single quotation mark \u2019
    "\u201c": '"',    # left double quotation mark  \u201c
    "\u201d": '"',    # right double quotation mark \u201d
    "\u2026": "...",  # ellipsis  …
    "\u00a0": " ",    # non-breaking space
    "\u00ad": "-",    # soft hyphen
    "\u2022": "*",    # bullet  •
    "\u25cf": "*",    # black circle
    "\u2192": "->",   # right arrow  ->
    "\u2190": "<-",   # left arrow
    "\u00b7": ".",    # middle dot
    "\u2212": "-",    # minus sign
    "\u00d7": "x",    # multiplication sign
    "\u00f7": "/",    # division sign
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03bc": "mu",
    "\u03c3": "sigma",
    "\u03c0": "pi",
})


def _safe_str(text: str) -> str:
    """
    Convert a string to a Latin-1-safe version for fpdf2 built-in fonts.

    Steps
    -----
    1. Apply the known Unicode → ASCII symbol map.
    2. Encode to Latin-1, replacing any remaining unmappable characters
       with '?' so fpdf never sees them.
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.translate(_UNICODE_REPLACEMENTS)
    # Strip anything still outside Latin-1 (e.g. emoji, CJK, etc.)
    text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text

def _make_serialisable(obj: Any) -> Any:
    """Recursively convert numpy / non-JSON types to Python natives."""
    try:
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if isinstance(obj, dict):
        return {k: _make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serialisable(i) for i in obj]
    return obj


def save_outputs(analysis: dict, output_dir: str = "outputs") -> str:
    """Persist all export formats to the output directory."""
    os.makedirs(output_dir, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(output_dir, f"analysis_{ts}")

    exp = Exporter()

    with open(f"{base}.txt", "wb") as f:
        f.write(exp.to_txt(analysis))

    kws = analysis.get("keywords", [])
    with open(f"{base}_keywords.csv", "wb") as f:
        f.write(exp.to_csv(kws))

    with open(f"{base}.json", "wb") as f:
        f.write(exp.to_json(analysis))

    logger.info("Outputs saved to: %s.*", base)
    return base
