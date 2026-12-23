from typing import TypedDict, List, Dict, Any


class ResearchState(TypedDict):

    # User input
    question: str

    # Retrieved RAG documents
    documents: List[Any]

    # Agent outputs
    research_findings: str

    specialist_insights: str

    evidence_review: str

    # Final response
    final_answer: str