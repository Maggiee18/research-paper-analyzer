import streamlit as st

def hero(title: str, subtitle: str, icon: str = "🧠"):
    """Renders a stunning hero section."""
    st.markdown(f"""
    <div class="hero-wrapper">
        <div style="font-size:4rem; margin-bottom:1.5rem">{icon}</div>
        <div class="hero-h1">{title}</div>
        <div style="font-size:1.1rem; opacity:0.8; max-width:700px; margin:0 auto">
            {subtitle}
        </div>
    </div>
    """, unsafe_allow_html=True)

def sidebar_brand(collapsed: bool = False):
    """Renders the Sidebar Logo and Project Name."""
    if not collapsed:
        st.markdown("""
        <div style="padding: 10px 15px; margin-bottom: 2rem">
            <div style="display:flex; align-items:center; gap:12px">
                <div style="background:var(--primary); width:35px; height:35px; border-radius:10px; display:flex; align-items:center; justify-content:center; color:white">
                    <i class="fas fa-microscope"></i>
                </div>
                <div style="font-family:'Playfair Display', serif; font-size:1.4rem; font-weight:800">
                    PaperMind AI
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:20px 0">
            <i class="fas fa-microscope" style="color:var(--primary); font-size:1.5rem"></i>
        </div>
        """, unsafe_allow_html=True)

def stat_cards(metrics: list):
    """
    Renders metric cards in a grid.
    metrics: list of (label, value, icon) tuples
    """
    cols = st.columns(len(metrics))
    for col, (label, val, icon) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="elite-card" style="text-align:center; padding:1.5rem">
                <div style="font-size:2rem; margin-bottom:0.5rem">{icon}</div>
                <div style="font-size:1.8rem; font-weight:800; color:var(--primary)">{val}</div>
                <div style="font-size:0.75rem; text-transform:uppercase; font-weight:700; opacity:0.6; letter-spacing:1px">{label}</div>
            </div>
            """, unsafe_allow_html=True)

def section_card(title: str, content: str, icon: str = "📄", accent_color: str = None):
    """Renders a large feature/content card."""
    accent = accent_color or "var(--primary)"
    st.markdown(f"""
    <div class="elite-card" style="border-left: 6px solid {accent}">
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:1rem">
            <span style="font-size:1.5rem">{icon}</span>
            <h3 style="margin:0; font-weight:700">{title}</h3>
        </div>
        <div style="font-size:1rem; line-height:1.6; opacity:0.9">
            {content}
        </div>
    </div>
    """, unsafe_allow_html=True)

def one_glance_card(og_data: dict):
    """Renders the 'DNA' of a paper in a 4-column grid."""
    cols = st.columns(4)
    labels = ["Problem", "Method", "Result", "Significance"]
    keys = ["problem", "method", "result", "significance"]
    
    for col, label, key in zip(cols, labels, keys):
        with col:
            st.markdown(f"""
            <div class="elite-card" style="padding:1.5rem; height:100%">
                <div style="font-size:0.7rem; font-weight:800; text-transform:uppercase; color:var(--primary); margin-bottom:0.8rem">
                    {label}
                </div>
                <div style="font-size:0.95rem; font-weight:500; line-height:1.4">
                    {og_data.get(key, 'N/A')}
                </div>
            </div>
            """, unsafe_allow_html=True)

def tag_pills(tags: list, color: str = None):
    """Renders a list of keywords as stylised pills."""
    accent = color or "var(--primary)"
    pills_html = "".join([
        f'<span style="display:inline-block; background:{accent}15; color:{accent}; padding:4px 12px; border-radius:30px; font-size:0.8rem; font-weight:600; margin-right:8px; margin-bottom:8px; border:1px solid {accent}30"># {tag}</span>'
        for tag in tags
    ])
    st.markdown(f'<div>{pills_html}</div>', unsafe_allow_html=True)

def divider():
    st.markdown('<hr style="border:0; border-top:1px solid var(--border); margin:2rem 0">', unsafe_allow_html=True)

def empty_state(icon: str, title: str, subtitle: str):
    st.markdown(f"""
    <div style="text-align:center; padding: 4rem 2rem; opacity:0.5">
        <div style="font-size:4rem; margin-bottom:1rem">{icon}</div>
        <h2 style="font-weight:700">{title}</h2>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def sidebar_item_overlay(label: str, icon: str, active: bool = False, collapsed: bool = False):
    """Visual overlay for custom collapsible sidebar items."""
    active_class = "active" if active else ""
    collapsed_class = "sidebar-collapsed" if collapsed else ""
    display_text = label if not collapsed else ""
    
    st.markdown(f"""
    <div class="sidebar-item {active_class} {collapsed_class}">
        <i class="fas {icon}"></i>
        <span class="sidebar-text">{display_text}</span>
    </div>
    """, unsafe_allow_html=True)
