# 🔬 Research Paper Analyzer

> An intelligent NLP-powered system that reads research PDFs and extracts summaries, keywords, topics, entities, and more — presented through a professional Streamlit dashboard.

---

## 📁 Folder Structure

```
ResearchPaperAnalyzer/
│── app.py                  ← Main Streamlit application
│── requirements.txt        ← All Python dependencies
│── README.md               ← This file
│
│── modules/
│   ├── __init__.py
│   ├── pdf_reader.py       ← PDF text extraction (PyPDF2 + pdfplumber + OCR)
│   ├── nlp_engine.py       ← Core NLP pipeline (spaCy, NLTK, TF-IDF, NER)
│   ├── summarizer.py       ← Extractive + Abstractive summarization
│   ├── topic_model.py      ← RAKE, KeyBERT, LDA topic modelling
│   ├── similarity.py       ← Sentence-BERT / TF-IDF similarity + plagiarism
│   └── utils.py            ← Tone detection, exports (TXT/CSV/JSON/PDF)
│
│── data/                   ← Put sample PDFs here
│── outputs/                ← Auto-generated export files
│── assets/                 ← Static assets (logo, etc.)
```

---

## ⚙️ Installation

### 1. Prerequisites
- Python 3.10 or 3.11 (recommended)
- pip
- (Optional) [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) for scanned PDFs

### 2. Create a virtual environment
```powershell
cd ResearchPaperAnalyzer
python -m venv venv
.\venv\Scripts\Activate
```

### 3. Install dependencies
```powershell
pip install -r requirements.txt
```

### 4. Download spaCy model
```powershell
python -m spacy download en_core_web_sm
```

### 5. (Optional) Install Tesseract OCR
Download from: https://github.com/UB-Mannheim/tesseract/wiki  
After installing, add its path to your environment or set in `pdf_reader.py`:
```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

---

## 🚀 Running Locally

```powershell
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🗺️ Workflow Explanation

```
PDF Upload
    │
    ▼
PDFReader.read_pdf()
    ├── PyPDF2 (primary extraction)
    ├── pdfplumber (fallback for complex layouts)
    └── OCR via pytesseract (fallback for scanned PDFs)
    │
    ▼
Section Detection
    ├── Abstract, Introduction, Methodology
    ├── Results, Conclusion, References
    └── DOI & Citation extraction
    │
    ▼
NLPEngine.process()
    ├── Text cleaning & normalisation
    ├── Tokenisation + stop-word removal
    ├── Lemmatisation (spaCy)
    ├── Sentence segmentation
    ├── Named Entity Recognition (NER)
    ├── TF-IDF keyword extraction
    ├── Domain classification (rule-based)
    └── Important sentence highlighting
    │
    ▼
Summarizer.summarize_all()
    ├── Extractive (TextRank / TF-IDF cosine)
    │   ├── Short (5 sentences)
    │   ├── Medium (12 sentences)
    │   └── Detailed (25 sentences)
    ├── Bullet-point summary
    ├── AI Abstractive (HuggingFace BART / DistilBART)
    └── Future work extraction (heuristic)
    │
    ▼
TopicModeler.extract_all()
    ├── RAKE keyword extraction
    ├── KeyBERT (BERT-based keyphrase)
    ├── LDA topic modelling (gensim / sklearn)
    └── Merged de-duplicated keyword list
    │
    ▼
ToneAnalyzer.analyze()
    └── Positive / Neutral / Critical / Exploratory
    │
    ▼
Streamlit Dashboard (7 pages)
    ├── Upload & Home
    ├── Analyse Paper
    ├── Summary View
    ├── Keywords & Entities
    ├── Topics View
    ├── Compare Papers (similarity heatmap)
    └── Export Report (TXT / CSV / JSON / PDF)
```

---

## 🧩 Pages

| Page | Description |
|------|-------------|
| 🏠 Upload & Home | Upload one or multiple PDFs, trigger analysis |
| 📄 Analyse Paper | Title, authors, sections, entities, DOI, tone |
| 📝 Summary View | Short / Medium / Detailed / Bullet / Abstractive AI |
| 🔑 Keywords & Entities | TF-IDF chart, word cloud, NER entities, stats |
| 🧭 Topics View | LDA pie chart, RAKE + KeyBERT keywords |
| 🔗 Compare Papers | Semantic similarity heatmap, plagiarism check |
| 📤 Export Report | Download as TXT, CSV, JSON, or PDF |

---

## 📊 NLP Techniques Used

| Technique | Library |
|-----------|---------|
| PDF extraction | PyPDF2, pdfplumber |
| OCR | pytesseract + pdf2image |
| Tokenisation & lemmatisation | spaCy |
| Stop-word removal | spaCy / NLTK |
| Named Entity Recognition | spaCy (en_core_web_sm) |
| TF-IDF keyword extraction | scikit-learn |
| RAKE keyword extraction | rake-nltk |
| BERT keyword extraction | KeyBERT |
| LDA topic modelling | gensim / scikit-learn |
| Extractive summarisation | TextRank (TF-IDF cosine) |
| Abstractive summarisation | HuggingFace Transformers (DistilBART) |
| Semantic similarity | Sentence-Transformers (all-MiniLM-L6-v2) |
| Sentiment / tone | Custom rule-based lexicon |
| Visualisation | Plotly, Matplotlib, WordCloud |
| Export | fpdf2, csv, json |

---

## 🧪 Sample Test PDFs

Download free sample research papers from:
- [arXiv.org](https://arxiv.org)
- [Semantic Scholar](https://www.semanticscholar.org)
- [PubMed Central](https://www.ncbi.nlm.nih.gov/pmc/)
- [IEEE Xplore](https://ieeexplore.ieee.org) (open-access papers)

Place them in the `data/` folder and upload from the app.

---

## 🔮 Future Improvements

1. **Multi-language support** — Detect and process non-English papers
2. **Citation graph** — Build a network graph of references
3. **Streaming summarisation** — Show AI summary token-by-token in real time
4. **Custom model fine-tuning** — Train on domain-specific corpora
5. **Database storage** — Save analyses to SQLite / PostgreSQL
6. **REST API** — Expose endpoints via FastAPI for programmatic access
7. **Browser extension** — Analyse papers directly from a browser
8. **Batch email report** — Auto-email summary reports
9. **Annotation mode** — Highlight and annotate sections in-browser
10. **Embedding search** — Semantic search across all uploaded papers

---

## 👩‍💻 Built With

- [Python 3.11](https://python.org)
- [Streamlit](https://streamlit.io)
- [spaCy](https://spacy.io)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [Sentence-Transformers](https://sbert.net)
- [gensim](https://radimrehurek.com/gensim/)
- [Plotly](https://plotly.com/python/)
- [fpdf2](https://pyfpdf.readthedocs.io/)

---

*Final-year Engineering Mini-Project • Research Paper Analyzer v1.0*
