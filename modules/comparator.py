import logging
from typing import List, Dict
from modules.similarity import SimilarityEngine

logger = logging.getLogger(__name__)

def compare_papers(papers: List[Dict]) -> Dict:
    """
    Computes side-by-side comparison for 2-5 papers.
    """
    engine = SimilarityEngine()
    sim_result = engine.similarity_matrix(papers)
    
    titles = [p.get("title", "Untitled") for p in papers]
    
    # Generic stats comparison
    stats = []
    for p in papers:
        stats.append({
            "Title": p.get("title", "Untitled")[:50],
            "Words": p.get("word_count", 0),
            "Pages": p.get("page_count", 0),
            "Domain": p.get("domain", "General"),
            "Keywords": len(p.get("keywords", [])),
            "paper_rank": 7 # placeholder for innovation rank
        })

    # Shared keywords
    all_kws = [set(k["keyword"] for k in p.get("keywords", [])) for p in papers]
    shared = set.intersection(*all_kws) if all_kws else set()
    
    unique = []
    for i, p_kws in enumerate(all_kws):
        unique.append(p_kws - shared)

    verdict = "Significant thematic overlap detected." if sim_result["pairs"][0]["similarity"] > 60 else "Papers explore distinct research areas."

    return {
        "titles": titles,
        "similarity_matrix": sim_result["matrix"],
        "stats": stats,
        "shared_keywords": list(shared),
        "unique_keywords": unique,
        "verdict": verdict,
        "methods": [p.get("abstract", "")[:500] for p in papers] # use abstract as method proxy
    }
