
from typing import TypedDict, List, Dict, Any


class ResearchState(TypedDict):

    question: str

    documents: List[Dict[str, Any]]

    research_findings: Dict[str, Any]

    specialist_insights: str

    evidence_review: str

    final_answer: str
