import json
import csv
import io
import logging
from datetime import datetime
from typing import Dict, Any

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from docx import Document

logger = logging.getLogger(__name__)

def export_pdf_report(analysis: Dict, summaries: Dict, insights: Dict) -> bytes:
    """Generates a professional PDF report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor("#1e3a8a"), spaceAfter=20)
    h2_style = ParagraphStyle('H2Style', parent=styles['Heading2'], fontSize=14, textColor=colors.HexColor("#3b82f6"), spaceBefore=15, spaceAfter=8)
    body_style = styles['BodyText']
    
    elements = []
    
    # 1. Header
    elements.append(Paragraph(f"PaperMind AI Research Report", title_style))
    elements.append(Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", body_style))
    elements.append(Spacer(1, 20))
    
    # 2. Meta
    elements.append(Paragraph(f"<b>Title:</b> {analysis.get('title', 'Untitled')}", body_style))
    elements.append(Paragraph(f"<b>Domain:</b> {analysis.get('domain', 'General')}", body_style))
    elements.append(Spacer(1, 15))
    
    # 3. Summaries
    elements.append(Paragraph("Executive Summary", h2_style))
    elements.append(Paragraph(summaries.get("executive", "N/A"), body_style))
    
    elements.append(Paragraph("One-Glance Intelligence", h2_style))
    og = summaries.get("one_glance", {})
    og_data = [
        ["Pivot", "Insight"],
        ["Problem", og.get("problem", "-")],
        ["Method", og.get("method", "-")],
        ["Result", og.get("result", "-")],
        ["Impact", og.get("significance", "-")]
    ]
    t = Table(og_data, colWidths=[100, 350])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor("#eff6ff")),
        ('TEXTCOLOR', (0,0), (1,0), colors.HexColor("#1d4ed8")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTNAME', (0,0), (1,0), 'Helvetica-Bold'),
        ('PADDING', (0,0), (-1,-1), 6)
    ]))
    elements.append(t)
    
    # 4. Insights
    elements.append(Paragraph("Research Insights", h2_style))
    for key, label in [("strengths", "Strengths"), ("weaknesses", "Weaknesses")]:
        elements.append(Paragraph(f"<b>{label}:</b>", body_style))
        for point in insights.get(key, []):
            elements.append(Paragraph(f"• {point}", body_style))
        elements.append(Spacer(1, 10))
    
    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()

def export_docx(analysis: Dict, summaries: Dict, insights: Dict) -> bytes:
    """Generates an editable DOCX report."""
    doc = Document()
    doc.add_heading('PaperMind AI Analysis Report', 0)
    
    doc.add_heading('Metadata', level=1)
    doc.add_paragraph(f"Title: {analysis.get('title', 'Untitled')}")
    doc.add_paragraph(f"Domain: {analysis.get('domain', 'General')}")
    
    doc.add_heading('Executive Summary', level=1)
    doc.add_paragraph(summaries.get("executive", ""))
    
    doc.add_heading('Key Insights', level=1)
    for point in insights.get("strengths", []):
        doc.add_paragraph(point, style='List Bullet')
        
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()

def export_json(analysis: Dict, summaries: Dict, insights: Dict) -> bytes:
    data = {
        "metadata": analysis,
        "summaries": summaries,
        "insights": insights,
        "timestamp": datetime.now().isoformat()
    }
    return json.dumps(data, indent=2, default=str).encode('utf-8')

def export_csv(analysis: Dict) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Field", "Value"])
    for k, v in analysis.items():
        if isinstance(v, (str, int, float)):
            writer.writerow([k, v])
    return buffer.getvalue().encode('utf-8')

def export_txt(analysis: Dict, summaries: Dict, insights: Dict) -> bytes:
    content = f"PAPERMIND AI REPORT\n{'='*20}\n"
    content += f"Title: {analysis.get('title','')}\n"
    content += f"Domain: {analysis.get('domain','')}\n\n"
    content += f"SUMMARY:\n{summaries.get('executive','')}\n\n"
    content += "INSIGHTS:\n"
    for p in insights.get("strengths", []):
        content += f"- {p}\n"
    return content.encode('utf-8')
