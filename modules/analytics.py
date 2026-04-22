import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud

def wordcloud_chart(keywords: list):
    """Generates a high-quality word cloud from keywords."""
    # Convert list of dicts to dict for WordCloud
    # Score in Yake: lower is better, so we use 1/(score + epsilon)
    word_freq = {k['keyword']: 1 / (k['score'] + 0.001) for k in keywords}
    
    wc = WordCloud(
        background_color=None,
        mode="RGBA",
        width=1000, height=600,
        colormap="viridis",
    ).generate_from_frequencies(word_freq)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis("off")
    fig.patch.set_alpha(0) # transparent background
    plt.tight_layout(pad=0)
    return fig

def keyword_frequency_chart(keywords: list, text: str):
    """Bar chart of top keywords and their scores."""
    df = pd.DataFrame(keywords)
    fig = px.bar(
        df.head(10), x="keyword", y="score",
        title="🔥 Top Research Keywords",
        template="plotly_dark",
        color="score",
        color_continuous_scale="Viridis"
    )
    fig.update_layout(showlegend=False)
    return fig

def section_wordcount_chart(sections: dict):
    """Pie chart of text distribution across sections."""
    df = pd.DataFrame(list(sections.items()), columns=["Section", "Words"])
    fig = px.pie(
        df, values="Words", names="Section",
        title="📖 Content Distribution",
        template="plotly_dark",
        hole=0.4
    )
    return fig

def reading_difficulty_gauge(difficulty: str, avg_sent_len: float):
    """Gauge chart for reading difficulty."""
    val = 50 # Default middle
    if "Easy" in difficulty: val = 25
    if "Hard" in difficulty or "Advanced" in difficulty: val = 85
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = val,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Reading Complexity: {difficulty}", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100]},
            'steps': [
                {'range': [0, 33], 'color': "green"},
                {'range': [33, 66], 'color': "orange"},
                {'range': [66, 100], 'color': "red"}],
            'bar': {'color': "white"}
        }
    ))
    fig.update_layout(template="plotly_dark", height=300)
    return fig

def similarity_heatmap(labels: list, matrix: list):
    """Heatmap showing semantic similarity between multiple papers."""
    fig = px.imshow(
        matrix,
        x=labels, y=labels,
        labels=dict(color="Similarity %"),
        title="🌡 Semantic Similarity Matrix",
        template="plotly_dark",
        color_continuous_scale="Plasma"
    )
    return fig

def innovation_radar(labels: list, stats_list: list):
    """Radar chart comparing innovation/complexity of multiple papers."""
    fig = go.Figure()
    
    for label, stats in zip(labels, stats_list):
        fig.add_trace(go.Scatterpolar(
            r=[stats.get('word_count',0)/500, stats.get('citation_count',0), stats.get('paper_rank', 5)],
            theta=['Scope', 'Citations', 'Impact'],
            fill='toself',
            name=label
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        template="plotly_dark",
        title="📡 Innovation Radar"
    )
    return fig
