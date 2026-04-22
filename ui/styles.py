import streamlit as st

def inject_css(theme="Dark"):
    """Injects premium Glassmorphism and responsive CSS based on the active theme."""
    
    primary_color = "#6366f1"
    bg_color = "#0f172a" if theme == "Dark" else "#ffffff"
    text_color = "#f8fafc" if theme == "Dark" else "#1e293b"
    card_bg = "rgba(30, 41, 59, 0.7)" if theme == "Dark" else "rgba(255, 255, 255, 0.9)"
    border_color = "rgba(255, 255, 255, 0.1)" if theme == "Dark" else "rgba(0, 0, 0, 0.05)"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Playfair+Display:ital,wght@0,700;0,800;1,700&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');

    :root {{
        --primary: {primary_color};
        --bg-main: {bg_color};
        --text-main: {text_color};
        --card-bg: {card_bg};
        --border: {border_color};
    }}

    .stApp {{
        background-color: var(--bg-main);
        font-family: 'Outfit', sans-serif;
        color: var(--text-main);
    }}

    /* --- Glassmorphism Cards --- */
    .elite-card {{
        background: var(--card-bg);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 24px;
        margin-bottom: 24px;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }}

    .elite-card:hover {{
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.2);
    }}

    /* --- Hero Section --- */
    .hero-wrapper {{
        padding: 4rem 2rem;
        text-align: center;
        background: linear-gradient(135deg, {primary_color}22 0%, {bg_color} 100%);
        border-radius: 32px;
        margin-bottom: 3rem;
        border: 1px solid var(--border);
    }}

    .hero-h1 {{
        font-family: 'Playfair Display', serif;
        font-size: 3.5rem;
        font-weight: 800;
        margin-bottom: 1rem;
    }}

    /* --- Sidebar Transition Logic --- */
    [data-testid="stSidebar"] {{
        background: {("#1e293b" if theme == "Dark" else "#f1f5f9")} !important;
        border-right: 1px solid var(--border);
        transition: width 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }}

    /* --- Custom Elements --- */
    .sidebar-item {{
        display: flex;
        align-items: center;
        padding: 10px 16px;
        margin: 4px 8px;
        border-radius: 12px;
        cursor: pointer;
        transition: all 0.2s;
        gap: 15px;
    }}

    .sidebar-item.active {{
        background: var(--primary);
        color: white;
    }}

    .sidebar-collapsed .sidebar-text {{
        display: none;
    }}
    
    /* Metrics Header */
    .sec-header {{
        font-size: 1.25rem;
        font-weight: 800;
        margin: 2rem 0 1.5rem 0;
        padding-left: 10px;
        border-left: 4px solid var(--primary);
    }}

    /* --- Visibility Fixes --- */
    label, .stTabs [data-baseweb="tab"] p, .stMarkdown p {{
        color: var(--text-main) !important;
        font-weight: 500 !important;
    }}

    /* Global widget label fix */
    div[data-testid="stWidgetLabel"] p {{
        color: var(--text-main) !important;
        font-size: 0.95rem !important;
    }}

    /* Primary Button visibility */
    button[kind="primary"] {{
        background-color: var(--primary) !important;
        color: white !important;
        border: none !important;
        box-shadow: 0 4px 15px {primary_color}44 !important;
    }}

    button[kind="secondary"] {{
        background-color: transparent !important;
        color: var(--text-main) !important;
        border: 1px solid var(--border) !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 10px;
        background-color: transparent;
    }}
    
    .stTabs [data-baseweb="tab"] {{
        border-radius: 12px;
        padding: 5px 20px;
    }}

    .stTabs [aria-selected="true"] {{
        background-color: {primary_color}22 !important;
    }}
    </style>
    """, unsafe_allow_html=True)
