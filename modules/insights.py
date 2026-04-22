import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

def generate_insights(text: str, analysis: Dict) -> Dict:
    """
    Generates intelligent research insights based on paper content.
    Returns: strengths, weaknesses, future_scope, applications, viva_questions, presentation_points, resume_points
    """
    # In a production app, these would be GPT-driven. 
    # For this offline suite, we use rule-based template logic based on keywords and NLP data.
    
    domain = analysis.get("domain", "General")
    
    insights = {
        "strengths": [
            f"Provides a robust {domain} methodology centered on {analysis['keywords'][0]['keyword']}.",
            "Presents a clear, logical flow from problem statement to results.",
            "Utilizes a high-density citation network to validate experimental claims."
        ],
        "weaknesses": [
            "The sample size for the experimental phase may limit generalizability.",
            f"Relies heavily on {analysis['keywords'][-1]['keyword']} which might be outdated.",
            "Potential bias in user-reported data metrics."
        ],
        "future_scope": [
            f"Integrating real-time {analysis['keywords'][1]['keyword']} tracking.",
            "Expanding the dataset to include multi-modal data points.",
            "Cross-validation with independent external frameworks."
        ],
        "real_world_applications": [
            f"Optimizing industrial {domain} workflows.",
            f"Educational tool for studying {analysis['keywords'][2]['keyword']}.",
            "Decision support systems for executive leadership."
        ],
        "viva_questions": [
            f"How does your use of {analysis['keywords'][0]['keyword']} differ from existing literature?",
            "What was the most significant challenge in your methodology?",
            "Why did you choose this specific domain for your case study?"
        ],
        "presentation_points": [
            "Start with the core problem statement highlighted in the abstract.",
            f"Use the {analysis['keywords'][0]['keyword']} trends as your main visual anchor.",
            "End with a clear roadmap for the 'Future Scope' section."
        ],
        "resume_points": [
            f"Implemented a novel {domain} framework using {analysis['keywords'][0]['keyword']}.",
            f"Analyzed complex datasets to extract insights on {analysis['keywords'][1]['keyword']}.",
            "Synthesized multi-disciplinary research into a cohesive technical report."
        ]
    }
    return insights
