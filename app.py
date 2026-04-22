"""
app.py — PaperMind AI | Elite Research Paper Intelligence
Refactored into a high-performance, modular SaaS architecture.
"""

import os, io, logging, json, time
import streamlit as st
from datetime import datetime

# ── 1. Page Config (Must be first) ───────────────────
st.set_page_config(
    page_title="PaperMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 2. Imports & Configuration ────────────────────────
from config import *
from ui import styles as S, components as C
from modules import (
    database, pdf_parser, url_fetcher, nlp_pipeline, 
    summarizer, insights, comparator, analytics, exporter
)

# Setup DB
db = database.init_db()

# ── 3. Session State ──────────────────────────────────
_DEFAULTS = {
    "theme":           DEFAULT_THEME,
    "user":            None,      # Auth user object
    "page":            "Dashboard",
    "analysis":        None,
    "active_paper":    None,
    "history_search":  "",
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

S.inject_css(st.session_state.theme)

# ── 4. Authentication Portal ──────────────────────────

def render_auth_portal():
    st.markdown("<div style='height:4rem'></div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2.5, 1])
    
    with col2:
        st.markdown(f"""
        <div style="text-align:center; margin-bottom:2rem">
            <h1 style="font-family:'Playfair Display', serif; font-size:3.5rem">Unlock Intelligence</h1>
            <p style="opacity:0.6; font-size:1.1rem">Log in to your Persistent Research Hub</p>
        </div>
        """, unsafe_allow_html=True)
        
        tab_login, tab_reg = st.tabs(["🔒 Secure Login", "📝 Create Account"])
        
        with tab_login:
            user = st.text_input("Username", key="l_user")
            pwd = st.text_input("Password", type="password", key="l_pwd")
            if st.button("Unlock Dashboard", use_container_width=True):
                res = db.authenticate_user(user, pwd)
                if res["status"] == "success":
                    st.session_state.user = res["user"]
                    st.rerun()
                elif res["status"] == "user_not_found": st.error("User not found.")
                elif res["status"] == "invalid_password": st.error("Incorrect password.")
                else: st.error(f"Error: {res.get('message')}")
        
        with tab_reg:
            fname = st.text_input("Full Name", placeholder="e.g. Nicola Tesla")
            r_user = st.text_input("New Username")
            r_pwd = st.text_input("Choose Password", type="password")
            if st.button("Initialize & Register", use_container_width=True):
                if db.register_user(r_user, fname, r_pwd):
                    st.success("Account created! Switch to Login tab to proceed.")
                else:
                    st.error("Username already exists.")

# ── 5. Sidebar Navigation ───────────────────────────

def render_sidebar():
    user = st.session_state.user
    C.sidebar_brand()
    
    st.sidebar.markdown(f"**Welcome, {user['full_name'].split()[0]}**")
    
    PAGES = {
        "🏠  Dashboard":       "Dashboard",
        "📤  Upload Paper":    "Upload",
        "🌐  Analyze URL":     "URL",
        "📝  Summary Hub":     "Summary",
        "📊  Analytics":       "Analytics",
        "🔍  Compare Papers":  "Compare",
        "💾  History":         "History",
        "⚙️  Settings":        "Settings",
    }
    
    for label, key in PAGES.items():
        active = st.session_state.page == key
        if st.sidebar.button(label, key=f"nav_{key}", use_container_width=True, 
                             type="primary" if active else "secondary"):
            st.session_state.page = key
            st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Recent Observations**")
    history = db.get_user_papers(user["id"], limit=8)
    for h in history:
        btn_label = f"📄 {h['title'][:25]}..."
        if st.sidebar.button(btn_label, key=f"hist_{h['id']}", use_container_width=True):
            full_p = db.get_full_analysis(h["id"], user["id"])
            if full_p:
                st.session_state.analysis = full_p
                st.session_state.page = "Summary"
                st.rerun()

    if st.sidebar.button("🚪 Logout", use_container_width=True):
        st.session_state.user = None
        st.rerun()

# ── 6. Pipeline ───────────────────

def run_analysis_pipeline(pdf_bytes: bytes, source_meta: dict) -> dict:
    user = st.session_state.user
    
    with st.spinner("📄 Extracting with Elite PyMuPDF Engine..."):
        parsed = pdf_parser.extract_text_from_pdf(pdf_bytes)
    
    if not parsed["text"]:
        st.error("Failed to parse PDF content.")
        return None

    with st.spinner("🧠 Running Hybrid NLP Pipeline..."):
        ana = nlp_pipeline.analyse(parsed["text"], parsed["metadata"])
        ana.update({
            "text": parsed["text"],
            "page_count": parsed["page_count"],
            "word_count": len(parsed["text"].split()),
            "source": source_meta.get("source"),
            "url": source_meta.get("url"),
            "filename": source_meta.get("filename")
        })

    with st.spinner("✍️ Synthesis in progress (Multi-tier Summaries)..."):
        sums = summarizer.generate_all_summaries(parsed["text"], ana.get("abstract"))

    with st.spinner("💡 Correlating Research Insights..."):
        ins = insights.generate_insights(parsed["text"], ana)

    with st.spinner("📊 Calculating Analytics..."):
        # Simple analytics object for DB
        anet = {
            "keywords": ana["keywords"], 
            "text_preview": parsed["text"][:1000],
            "difficulty": "Moderate" # placeholder
        }

    # 1. Save Base Media
    paper_id = db.save_paper(user["id"], ana)
    
    # 2. Save Details
    db.update_paper_details(paper_id, "summaries_json", sums)
    db.update_paper_details(paper_id, "insights_json", ins)
    db.update_paper_details(paper_id, "analytics_json", anet)
    db.update_paper_details(paper_id, "nlp_json", ana)

    # 3. Finalize
    full = db.get_full_analysis(paper_id, user["id"])
    st.session_state.analysis = full
    return full

# ── 7. Page Handlers ───────────────────

def page_dashboard():
    C.hero("PaperMind AI", "Professional Research Intelligence. Unleashed.", "🧠")
    
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📤 Upload PDF", use_container_width=True): st.session_state.page = "Upload"; st.rerun()
    with c2:
        if st.button("🌐 Analyze URL", use_container_width=True): st.session_state.page = "URL"; st.rerun()
    
    C.divider()
    all_p = db.get_user_papers(st.session_state.user["id"])
    C.stat_cards([
        ("Research Vault", str(len(all_p)), "📚"),
        ("Knowledge Stars", str(sum(1 for p in all_p if p.get('starred'))), "⭐"),
        ("Processing Engine", "Elite v2.0", "⚙️")
    ])

def page_upload():
    C.hero("Upload Research", "Drop multiple PDFs for batch intelligence.", "📤")
    files = st.file_uploader("Select PDFs", type=["pdf"], accept_multiple_files=True)
    
    if files:
        if st.button(f"🚀 Analyze {len(files)} Paper(s)", use_container_width=True):
            for f in files:
                with st.spinner(f"Processing: {f.name}"):
                    run_analysis_pipeline(f.read(), {"filename": f.name, "source": "upload"})
            st.success(f"Successfully synthesized {len(files)} papers!")
            st.session_state.page = "History"
            st.rerun()

def page_url():
    C.hero("Global URL Entry", "arXiv, ACM, IEEE, DOI support.", "🌐")
    url = st.text_input("Paste Research URL", placeholder="https://doi.org/...")
    if url and st.button("🚀 Fetch & Analyze", use_container_width=True):
        with st.spinner("⬇️ Elite Discovery in progress..."):
            fetched = url_fetcher.fetch_paper_from_url(url)
            run_analysis_pipeline(fetched["bytes"], {
                "source": fetched["source"],
                "url": fetched["resolved_url"],
                "filename": fetched["filename"]
            })
            st.session_state.page = "Summary"
            st.rerun()

def page_summary():
    if not st.session_state.analysis:
        C.empty_state("📭", "Vault Empty", "Analyze a paper to see it here.")
        return
    
    a = st.session_state.analysis
    s = a.get("summaries", {})
    ins = a.get("insights", {})

    C.hero(a.get("title", ""), f"{a.get('domain')} · {a.get('word_count')} words", "📄")
    
    tabs = st.tabs(["👁 One-Glance", "⚡ Quick", "🎓 Student", "💼 Executive", "🔬 Technical"])
    with tabs[0]: 
        og = s.get("one_glance", {})
        if og: C.one_glance_card(og)
    with tabs[1]: st.markdown(s.get("quick", ""))
    with tabs[2]: st.info(s.get("student", ""))
    with tabs[3]: st.write(s.get("executive", ""))
    with tabs[4]: st.text_area("Source Excerpt", s.get("technical", ""), height=300)

    C.divider()
    st.subheader("🔭 Insights & Intelligence")
    i_tabs = st.tabs(["💪 Strengths", "⚠️ Weaknesses", "🚀 Future", "🎓 Resume"])
    with i_tabs[0]: st.success("\n".join([f"• {p}" for p in ins.get("strengths", [])]))
    with i_tabs[1]: st.error("\n".join([f"• {p}" for p in ins.get("weaknesses", [])]))
    with i_tabs[2]: st.info("\n".join([f"• {p}" for p in ins.get("future_scope", [])]))
    with i_tabs[3]: st.info("\n".join([f"• {p}" for p in ins.get("resume_points", [])]))

    C.divider()
    st.subheader("📦 Intelligence Export")
    cols = st.columns(5)
    formats = [("📄", "pdf"), ("📝", "docx"), ("📃", "txt"), ("📊", "csv"), ("🗃", "json")]
    for col, (icon, fmt) in zip(cols, formats):
        if col.button(f"{icon} Export {fmt.upper()}", use_container_width=True):
            if fmt == "pdf": 
                data = exporter.export_pdf_report(a, s, ins)
                mime = "application/pdf"
            elif fmt == "docx": 
                data = exporter.export_docx(a, s, ins)
                mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            elif fmt == "txt":
                data = exporter.export_txt(a, s, ins)
                mime = "text/plain"
            elif fmt == "csv":
                data = exporter.export_csv(a)
                mime = "text/csv"
            elif fmt == "json":
                data = exporter.export_json(a, s, ins)
                mime = "application/json"
            
            st.download_button("Download Ready!", data, file_name=f"report.{fmt}", mime=mime)

def page_analytics():
    if not st.session_state.analysis: return
    a = st.session_state.analysis
    
    C.hero("Deep Analytics", "Visual correlation of research data.", "📊")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(analytics.keyword_frequency_chart(a["keywords"], ""), use_container_width=True)
    with col2:
        st.plotly_chart(analytics.reading_difficulty_gauge("High Density", 25.5), use_container_width=True)

    C.divider()
    st.subheader("☁️ Conceptual Word Cloud")
    st.pyplot(analytics.wordcloud_chart(a["keywords"]), clear_figure=True)

def page_history():
    user = st.session_state.user
    C.hero("Research History", "Access your persistent knowledge hub.", "💾")
    search = st.text_input("🔍 Search History")
    papers = db.get_user_papers(user["id"], search)
    
    for p in papers:
        is_starred = p.get('starred', 0) == 1
        star_icon = "⭐" if is_starred else "📄"
        with st.expander(f"{star_icon} {p['title']}"):
            st.markdown(f"**Domain:** {p['domain']} | **Date:** {p['processed_at']}")
            col1, col2, col3 = st.columns(3)
            if col1.button("📂 Load", key=f"ld_{p['id']}"):
                st.session_state.analysis = db.get_full_analysis(p["id"], user["id"])
                st.session_state.page = "Summary"; st.rerun()
            
            star_label = "⭐ Unstar" if is_starred else "⭐ Star"
            if col2.button(star_label, key=f"st_{p['id']}"): 
                db.toggle_star(p["id"], user["id"])
                if not is_starred: st.toast(f"Starred: {p['title'][:30]}...")
                st.rerun()
            
            if col3.button("🗑 Delete", key=f"dl_{p['id']}", type="primary"): 
                db.delete_paper(p["id"], user["id"])
                st.rerun()

def page_compare():
    C.hero("Compare Papers", "Side-by-side semantic correlation & innovation radar.", "🔍")
    
    files = st.file_uploader("Upload 2–5 PDFs to compare", type=["pdf"], accept_multiple_files=True)
    
    if not files or len(files) < 2:
        C.empty_state("📊", "Comparison Mode", "Upload at least 2 papers to see side-by-side analytics.")
        return

    if st.button(f"🔍 Run Deep Comparison ({len(files)})", use_container_width=True):
        papers_data = []
        progress = st.progress(0)
        for i, f in enumerate(files):
            with st.spinner(f"Analyzing {f.name}..."):
                # Use a lightweight parse for comparison
                parsed = pdf_parser.extract_text_from_pdf(f.read())
                ana = nlp_pipeline.analyse(parsed["text"], parsed["metadata"])
                ana["text"] = parsed["text"]
                ana["page_count"] = parsed["page_count"]
                papers_data.append(ana)
            progress.progress((i + 1) / len(files))

        res = comparator.compare_papers(papers_data)
        
        st.subheader(f"📋 Verdict: {res['verdict']}")
        
        # 1. Heatmap
        st.plotly_chart(analytics.similarity_heatmap(res["titles"], res["similarity_matrix"]), use_container_width=True)
        
        # 2. Radar
        st.plotly_chart(analytics.innovation_radar(res["titles"], res["stats"]), use_container_width=True)
        
        # 3. Keywords
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Shared Keywords**")
            C.tag_pills(res["shared_keywords"])
        with c2:
            st.markdown("**Unique Keyword Insights**")
            for title, uq in zip(res["titles"], res["unique_keywords"]):
                st.markdown(f"_{title[:30]}..._")
                C.tag_pills(list(uq)[:5], color="#10b981")
def page_settings():
    C.hero("Settings", "Customize PaperMind to your workflow.", "⚙️")
    
    st.subheader("🎨 Appearance")
    theme = st.radio("Theme Mode", ["Dark", "Light"], 
                     index=0 if st.session_state.theme == "Dark" else 1,
                     horizontal=True)
    
    if theme != st.session_state.theme:
        st.session_state.theme = theme
        st.rerun()

    C.divider()
    st.subheader("🧠 Intelligence Status")
    st.info(f"**Model:** {SUMMARIZER_MODEL}\n\n**NLP Engine:** spaCy (en_core_web_sm) + Yake Hybrid")
    
    C.divider()
    st.subheader("ℹ️ About")
    st.markdown(f"""
    **{APP_NAME}** v{APP_VERSION}  
    *{APP_TAGLINE}*
    
    Built with Python, Streamlit, and Elite NLP Modules.
    """)


def main():
    if not st.session_state.user:
        render_auth_portal()
    else:
        render_sidebar()
        p = st.session_state.page
        if p == "Dashboard": page_dashboard()
        elif p == "Upload": page_upload()
        elif p == "URL": page_url()
        elif p == "Summary": page_summary()
        elif p == "Analytics": page_analytics()
        elif p == "Compare": page_compare()
        elif p == "History": page_history()
        elif p == "Settings": page_settings()

if __name__ == "__main__":
    main()
