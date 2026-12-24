
from pydantic import BaseModel, Field
from typing import List


class EvidenceReference(BaseModel):
    source: str = Field(
        description="Original source filename"
    )

    chunk_id: int = Field(
        description="Original document chunk ID"
    )

    evidence_quote: str = Field(
        description="Exact supporting quotation from the document"
    )


class ResearchFinding(BaseModel):

    claim: str = Field(
        description="Important research finding"
    )

    explanation: str = Field(
        description="Explanation of the finding based on evidence"
    )

    evidence: List[EvidenceReference] = Field(
        description="Supporting document references"
    )


class ResearchReport(BaseModel):

    question: str

    findings: List[ResearchFinding] = Field(
        description="Evidence-backed research findings"
    )

    research_gaps: List[str] = Field(
        description="Information not available in retrieved documents"
    )

    summary: str = Field(
        description="Brief summary of research results"
    )
